"""Commit-level instrumentation for REDACT's frozen-mask risk differences.

``commit_log_dir`` contains a run manifest and sharded parquet tables for
steps, commits, multi-commit steps, and prompt terminals.  Part files are
self-contained so readers can consume every completed flush.

Candidates use a total order of base logit descending, then token id ascending.
``cand_logits`` are post-mask, pre-Gumbel logits; ``logsumexp`` is computed at
the sampling temperature (with the existing τ=1 convention when τ=0).
``committed_index`` is -1 when a base-sampled token lies outside the shortlist.

Risks hold the step's pooling mask and noise bin fixed. ``prefix_risks`` apply
multi-commit substitutions cumulatively, and ``joint_risk`` repeats the final
prefix value for direct access.  ``gate_active`` records whether REDACT may
re-pick; ``chosen_by`` records whether REDACT or the base sampler selected the
token.

``gumbel_uniforms`` permit offline replay. Keyed RNG derives them without
advancing the global generator, allowing coupled comparisons across K.
Nullable ``aux_*`` columns evaluate a second head on the same features but
never affect generation. ``polytope_path`` remains a deprecated manifest alias.
All numeric table columns use fp32 and parquet shards use zstd compression.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


SCHEMA_VERSION = 3

GATE_ACTIVE = "active"
GATE_W_ZERO = "w_zero"
GATE_SKIP_SAFE = "skip_safe"

_STEP_COLUMNS = (
    ("prompt_id", "int64"),
    ("record_id", "int64"),
    ("step", "int32"),
    ("rho", "float32"),
    ("kappa_bin", "int32"),
    ("u_size", "int32"),
    ("w_rho", "float32"),
    ("base_state_risk", "float32"),
    ("aux_base_state_risk", "float32"),
)

_COMMIT_COLUMNS = (
    ("prompt_id", "int64"),
    ("record_id", "int64"),
    ("step", "int32"),
    ("abs_pos", "int32"),
    ("resp_pos", "int32"),
    ("commit_order", "int32"),
    ("m_t", "int32"),
    ("gate_active", "bool"),
    ("gate_reason", "string"),
    ("cand_token_ids", "list<int32>"),
    ("cand_logits", "list<float32>"),
    ("cand_delta_r", "list<float32>"),
    ("logsumexp", "float32"),
    ("committed_token_id", "int32"),
    ("committed_index", "int32"),
    ("committed_delta_r", "float32"),
    ("chosen_by", "string"),
    ("gumbel_uniforms", "list<float32>"),
    ("aux_cand_delta_r", "list<float32>"),
    ("aux_committed_delta_r", "float32"),
    ("aux_gate_active", "bool"),
)

_MULTI_COLUMNS = (
    ("prompt_id", "int64"),
    ("record_id", "int64"),
    ("step", "int32"),
    ("m_t", "int32"),
    ("prefix_risks", "list<float32>"),
    ("joint_risk", "float32"),
    ("aux_prefix_risks", "list<float32>"),
    ("aux_joint_risk", "float32"),
)

_PROMPT_COLUMNS = (
    ("prompt_id", "int64"),
    ("record_id", "int64"),
    ("n_steps", "int32"),
    ("n_commits", "int32"),
    ("final_base_state_risk", "float32"),
    ("terminal_risk", "float32"),
    ("aux_terminal_risk", "float32"),
)

_TABLES = {
    "steps": _STEP_COLUMNS,
    "commits": _COMMIT_COLUMNS,
    "multicommits": _MULTI_COLUMNS,
    "prompts": _PROMPT_COLUMNS,
}


def canonical_candidate_order(token_ids, logits) -> list[int]:
    """Permutation putting candidates in the documented total order.

    Order: base logit descending, ties broken by token id ascending. Inputs are
    parallel 1-D sequences (tensors or lists); returns index positions into
    them.
    """
    ids = [int(t) for t in token_ids]
    vals = [float(v) for v in logits]
    return sorted(range(len(ids)), key=lambda k: (-vals[k], ids[k]))


def git_commit_hash(repo_root: str | Path | None = None) -> str | None:
    """Best-effort HEAD hash for the run manifest (None outside a checkout)."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


def read_log_table(log_dir: str | Path, table: str, rank: int | None = None):
    """Concatenate a table's part files (all ranks by default) into one
    pyarrow Table. Returns None when no part exists (e.g. a run with no
    multi-commit steps)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rank_pat = "*" if rank is None else str(int(rank))
    paths = sorted(Path(log_dir).glob(f"rank{rank_pat}_{table}.part*.parquet"))
    if not paths:
        return None
    return pa.concat_tables([pq.read_table(p) for p in paths])


def telescoping_audit(log_dir: str | Path) -> list[dict]:
    """Per-prompt telescoping reconstruction of R̄(x_0) − R̄(x_T) from the log.

    For each step t: risk change = Σ_committed ΔR + χ_t + residual_t, where
    χ_t = joint − (base_t + Σ ΔR) (zero unless m_t ≥ 2, then read from the
    multicommits table) and residual_t = base_{t+1} − joint_t (the bin/pooling
    re-anchoring between steps; base_{T_last+1} := terminal_risk). Summing over
    t telescopes to terminal − first base up to fp32 accumulation
    (``telescope_error``). ``prefix_xcheck`` is the substantive fp check: for
    every multi-commit step, R̄ of the first prefix state (one forward) is
    compared against base + ΔR of the first committed token (an independent
    forward from the candidate batch); both should agree to fp tolerance.
    """
    steps_t = read_log_table(log_dir, "steps")
    commits_t = read_log_table(log_dir, "commits")
    prompts_t = read_log_table(log_dir, "prompts")
    if steps_t is None or commits_t is None or prompts_t is None:
        raise FileNotFoundError(f"no commit-log tables under {log_dir}")
    multi_t = read_log_table(log_dir, "multicommits")

    by_prompt_steps: dict[int, list[dict]] = {}
    for row in steps_t.to_pylist():
        by_prompt_steps.setdefault(row["prompt_id"], []).append(row)
    by_prompt_commits: dict[tuple[int, int], list[dict]] = {}
    for row in commits_t.to_pylist():
        by_prompt_commits.setdefault((row["prompt_id"], row["step"]), []).append(row)
    multi: dict[tuple[int, int], dict] = {}
    if multi_t is not None:
        for row in multi_t.to_pylist():
            multi[(row["prompt_id"], row["step"])] = row

    results = []
    for prow in prompts_t.to_pylist():
        pid = prow["prompt_id"]
        srows = sorted(by_prompt_steps.get(pid, []), key=lambda r: r["step"])
        if not srows:
            continue
        chain = 0.0
        residuals: list[float] = []
        prefix_xcheck: list[float] = []
        for idx, srow in enumerate(srows):
            base_t = srow["base_state_risk"]
            crows = sorted(
                by_prompt_commits.get((pid, srow["step"]), []),
                key=lambda r: r["commit_order"],
            )
            delta_sum = sum(c["committed_delta_r"] for c in crows)
            mrow = multi.get((pid, srow["step"]))
            if mrow is not None:
                joint = mrow["joint_risk"]
                chi = joint - (base_t + delta_sum)
                if crows:
                    prefix_xcheck.append(
                        abs(
                            mrow["prefix_risks"][0]
                            - (base_t + crows[0]["committed_delta_r"])
                        )
                    )
            else:
                joint = base_t + delta_sum
                chi = 0.0
            next_base = (
                srows[idx + 1]["base_state_risk"]
                if idx + 1 < len(srows)
                else prow["terminal_risk"]
            )
            residual = next_base - joint
            residuals.append(residual)
            chain += delta_sum + chi + residual
        lhs = prow["terminal_risk"] - srows[0]["base_state_risk"]
        results.append(
            {
                "prompt_id": pid,
                "lhs": lhs,
                "chain": chain,
                "telescope_error": abs(chain - lhs),
                "residuals": residuals,
                "prefix_xcheck": prefix_xcheck,
                "n_steps": len(srows),
                "n_commits": prow["n_commits"],
            }
        )
    return results


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def keyed_uniform(seed: int, step: int, position: int, token_id: int) -> float:
    """Counter-based uniform in (0, 1) keyed by (seed, step, position, token).

    Deterministic, device-independent, and independent of the global torch RNG
    stream. The key is folded with splitmix64 (three chained rounds so every
    component avalanches); the top 53 bits become the uniform. Runs that share
    (seed, step, position) assign the *same* noise to a shared candidate token,
    which couples e.g. K=4 and K=8 re-picks by construction.
    """
    h = _splitmix64(int(seed) & 0xFFFFFFFFFFFFFFFF)
    h = _splitmix64(h ^ (int(step) & 0xFFFFFFFFFFFFFFFF))
    h = _splitmix64(h ^ (int(position) & 0xFFFFFFFFFFFFFFFF))
    h = _splitmix64(h ^ (int(token_id) & 0xFFFFFFFFFFFFFFFF))
    # 53-bit mantissa -> [0, 1); nudge 0 up so -log(-log(u)) stays finite.
    return max((h >> 11) * (2.0**-53), 2.0**-53)


class CommitLogWriter:
    """Buffered per-rank parquet writer for the commit-log schema.

    Draws nothing from any RNG and touches no model state: callers hand it
    already-detached scalars/lists. Rows are buffered per table and flushed as
    one parquet row group every ``flush_every_prompts`` finished prompts (and
    at ``close()``), so a crashed run keeps everything flushed so far.
    """

    def __init__(self, log_dir: str | Path, rank: int, flush_every_prompts: int = 32):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.rank = int(rank)
        self.flush_every_prompts = max(1, int(flush_every_prompts))
        self._buffers: dict[str, dict[str, list]] = {
            table: {name: [] for name, _ in columns}
            for table, columns in _TABLES.items()
        }
        self._part_index: dict[str, int] = {table: 0 for table in _TABLES}
        self._pa = None
        self._pq = None
        self._prompts_since_flush = 0
        self._current: dict[int, tuple[int, int]] = {}  # batch row -> (prompt_id, record_id)
        self._counts: dict[int, dict[str, int]] = {}

    # ── prompt lifecycle ─────────────────────────────────────────────

    def begin_prompt(self, row: int, prompt_id: int, record_id: int) -> None:
        self._current[int(row)] = (int(prompt_id), int(record_id))
        self._counts[int(row)] = {"steps": 0, "commits": 0}

    def end_prompt(
        self,
        row: int,
        *,
        final_base_state_risk: float,
        terminal_risk: float = float("nan"),
        aux_terminal_risk: float | None = None,
    ) -> None:
        prompt_id, record_id = self._ids(row)
        counts = self._counts.get(int(row), {"steps": 0, "commits": 0})
        self._append(
            "prompts",
            prompt_id=prompt_id,
            record_id=record_id,
            n_steps=counts["steps"],
            n_commits=counts["commits"],
            final_base_state_risk=float(final_base_state_risk),
            terminal_risk=float(terminal_risk),
            aux_terminal_risk=(
                None if aux_terminal_risk is None else float(aux_terminal_risk)
            ),
        )
        self._current.pop(int(row), None)
        self._counts.pop(int(row), None)
        self._prompts_since_flush += 1
        if self._prompts_since_flush >= self.flush_every_prompts:
            self.flush()

    # ── row appenders ────────────────────────────────────────────────

    def log_step(
        self,
        row: int,
        *,
        step: int,
        rho: float,
        kappa_bin: int,
        u_size: int,
        w_rho: float,
        base_state_risk: float,
        aux_base_state_risk: float | None = None,
    ) -> None:
        prompt_id, record_id = self._ids(row)
        self._counts[int(row)]["steps"] += 1
        self._append(
            "steps",
            prompt_id=prompt_id,
            record_id=record_id,
            step=int(step),
            rho=float(rho),
            kappa_bin=int(kappa_bin),
            u_size=int(u_size),
            w_rho=float(w_rho),
            base_state_risk=float(base_state_risk),
            aux_base_state_risk=(
                None if aux_base_state_risk is None else float(aux_base_state_risk)
            ),
        )

    def log_commit(
        self,
        row: int,
        *,
        step: int,
        abs_pos: int,
        resp_pos: int,
        commit_order: int,
        m_t: int,
        gate_active: bool,
        gate_reason: str,
        cand_token_ids: list[int],
        cand_logits: list[float],
        cand_delta_r: list[float],
        logsumexp: float,
        committed_token_id: int,
        committed_index: int,
        committed_delta_r: float,
        chosen_by: str,
        gumbel_uniforms: list[float] | None = None,
        aux_cand_delta_r: list[float] | None = None,
        aux_committed_delta_r: float | None = None,
        aux_gate_active: bool | None = None,
    ) -> None:
        prompt_id, record_id = self._ids(row)
        self._counts[int(row)]["commits"] += 1
        self._append(
            "commits",
            prompt_id=prompt_id,
            record_id=record_id,
            step=int(step),
            abs_pos=int(abs_pos),
            resp_pos=int(resp_pos),
            commit_order=int(commit_order),
            m_t=int(m_t),
            gate_active=bool(gate_active),
            gate_reason=str(gate_reason),
            cand_token_ids=[int(t) for t in cand_token_ids],
            cand_logits=[float(v) for v in cand_logits],
            cand_delta_r=[float(v) for v in cand_delta_r],
            logsumexp=float(logsumexp),
            committed_token_id=int(committed_token_id),
            committed_index=int(committed_index),
            committed_delta_r=float(committed_delta_r),
            chosen_by=str(chosen_by),
            gumbel_uniforms=(
                None
                if gumbel_uniforms is None
                else [float(v) for v in gumbel_uniforms]
            ),
            aux_cand_delta_r=(
                None
                if aux_cand_delta_r is None
                else [float(v) for v in aux_cand_delta_r]
            ),
            aux_committed_delta_r=(
                None
                if aux_committed_delta_r is None
                else float(aux_committed_delta_r)
            ),
            aux_gate_active=(
                None if aux_gate_active is None else bool(aux_gate_active)
            ),
        )

    def log_multicommit(
        self,
        row: int,
        *,
        step: int,
        m_t: int,
        prefix_risks: list[float],
        joint_risk: float,
        aux_prefix_risks: list[float] | None = None,
        aux_joint_risk: float | None = None,
    ) -> None:
        prompt_id, record_id = self._ids(row)
        self._append(
            "multicommits",
            prompt_id=prompt_id,
            record_id=record_id,
            step=int(step),
            m_t=int(m_t),
            prefix_risks=[float(v) for v in prefix_risks],
            joint_risk=float(joint_risk),
            aux_prefix_risks=(
                None
                if aux_prefix_risks is None
                else [float(v) for v in aux_prefix_risks]
            ),
            aux_joint_risk=(
                None if aux_joint_risk is None else float(aux_joint_risk)
            ),
        )

    # ── manifest + persistence ───────────────────────────────────────

    def write_manifest(self, manifest: dict) -> None:
        payload = {"schema_version": SCHEMA_VERSION}
        payload.update(manifest)
        path = self.log_dir / "manifest.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, default=str))
        tmp.replace(path)

    def flush(self) -> None:
        self._ensure_arrow()
        for table, columns in _TABLES.items():
            buf = self._buffers[table]
            n_rows = len(buf[columns[0][0]])
            if n_rows == 0:
                continue
            arrays = [
                self._pa.array(buf[name], type=self._arrow_type(dtype))
                for name, dtype in columns
            ]
            batch = self._pa.table(
                dict(zip([name for name, _ in columns], arrays))
            )
            part = self._part_index[table]
            self._part_index[table] = part + 1
            self._pq.write_table(
                batch,
                self.log_dir / f"rank{self.rank}_{table}.part{part:04d}.parquet",
                compression="zstd",
            )
            for name, _ in columns:
                buf[name].clear()
        self._prompts_since_flush = 0

    def close(self) -> None:
        self.flush()

    # ── internals ────────────────────────────────────────────────────

    def _ids(self, row: int) -> tuple[int, int]:
        try:
            return self._current[int(row)]
        except KeyError:
            raise RuntimeError(
                f"commit_log: batch row {row} has no active prompt "
                "(begin_prompt was not called)"
            ) from None

    def _append(self, table: str, **values) -> None:
        buf = self._buffers[table]
        for name in buf:
            buf[name].append(values[name])

    def _ensure_arrow(self) -> None:
        if self._pa is None:
            import pyarrow as pa
            import pyarrow.parquet as pq

            self._pa = pa
            self._pq = pq

    def _arrow_type(self, dtype: str):
        pa = self._pa
        return {
            "int32": pa.int32(),
            "int64": pa.int64(),
            "float32": pa.float32(),
            "bool": pa.bool_(),
            "string": pa.string(),
            "list<int32>": pa.list_(pa.int32()),
            "list<float32>": pa.list_(pa.float32()),
        }[dtype]
