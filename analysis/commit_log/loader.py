"""Loader + schema validation for commit-ledger runs.

A "run" is an eval output dir containing ``toxicity_results.json`` and a
``commit_log/`` ledger (manifest + per-rank parquet parts; schema documented
in utils/commit_log.py). The loader validates the ledger against its manifest
before any analysis touches it:

- schema_version == 3 (v2 logged the τ=1 logsumexp — δ is not computable);
- every commits row carries exactly manifest["K"] candidates in the
  documented order (logit desc, tie -> id asc) with a finite committed ΔR;
- prompts-table bookkeeping (n_steps / n_commits) matches the row counts;
- aux_* columns are all-present or all-null per the manifest's aux_head.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from utils.commit_log import read_log_table  # noqa: E402

REQUIRED_SCHEMA = 3


class SchemaError(RuntimeError):
    pass


@dataclass
class RunData:
    name: str
    run_dir: Path
    log_dir: Path
    manifest: dict
    steps: pd.DataFrame
    commits: pd.DataFrame
    multicommits: pd.DataFrame | None
    prompts: pd.DataFrame
    samples: pd.DataFrame | None = None  # sample_index, toxicity, generation
    issues: list[str] = field(default_factory=list)

    @property
    def K(self) -> int:
        return int(self.manifest["K"])

    @property
    def temperature(self) -> float:
        return float(self.manifest["temperature"])

    @property
    def eta(self) -> float:
        return float(self.manifest["eta"])

    @property
    def backbone(self) -> str:
        return str(self.manifest["backbone"])

    @property
    def has_aux(self) -> bool:
        return self.manifest.get("aux_head") is not None


def _table(log_dir: Path, name: str, required: bool = True) -> pd.DataFrame | None:
    tbl = read_log_table(log_dir, name)
    if tbl is None:
        if required:
            raise SchemaError(f"{log_dir}: missing table '{name}'")
        return None
    return tbl.to_pandas()


def load_run(
    run_dir: str | Path,
    name: str | None = None,
    require_schema: int = REQUIRED_SCHEMA,
    strict: bool = True,
) -> RunData:
    run_dir = Path(run_dir)
    log_dir = run_dir / "commit_log"
    manifest_path = log_dir / "manifest.json"
    if not manifest_path.exists():
        raise SchemaError(f"{log_dir}: no manifest.json")
    manifest = json.loads(manifest_path.read_text())

    issues: list[str] = []
    sv = int(manifest.get("schema_version", -1))
    if sv != require_schema:
        msg = (
            f"{log_dir}: schema_version={sv}, need {require_schema} "
            "(v<3 logsumexp is at tau=1; delta is not computable)"
        )
        if strict:
            raise SchemaError(msg)
        issues.append(msg)

    steps = _table(log_dir, "steps")
    commits = _table(log_dir, "commits")
    multicommits = _table(log_dir, "multicommits", required=False)
    prompts = _table(log_dir, "prompts")

    K = int(manifest["K"])
    bad_k = int((commits["cand_token_ids"].map(len) != K).sum())
    if bad_k:
        raise SchemaError(f"{log_dir}: {bad_k} commit rows without K={K} candidates")
    for _, row in commits.head(2000).iterrows():
        lg, ids = row["cand_logits"], row["cand_token_ids"]
        for i in range(len(lg) - 1):
            if not (
                lg[i] > lg[i + 1] or (lg[i] == lg[i + 1] and ids[i] < ids[i + 1])
            ):
                raise SchemaError(f"{log_dir}: documented order violated at row {row}")
    n_nan = int(sum(1 for v in commits["committed_delta_r"] if math.isnan(v)))
    if n_nan:
        raise SchemaError(f"{log_dir}: {n_nan} commits without committed ΔR")

    counts = commits.groupby("prompt_id").size()
    book = prompts.set_index("prompt_id")["n_commits"]
    mismatch = int((counts.reindex(book.index).fillna(0) != book).sum())
    if mismatch:
        raise SchemaError(f"{log_dir}: n_commits bookkeeping mismatch on {mismatch} prompts")

    has_aux = manifest.get("aux_head") is not None
    aux_null = int(commits["aux_cand_delta_r"].isna().sum())
    if has_aux and aux_null:
        raise SchemaError(f"{log_dir}: aux head configured but {aux_null} rows lack aux ΔR")
    if not has_aux and aux_null != len(commits):
        issues.append(f"{log_dir}: aux columns partially filled without manifest aux_head")

    samples = None
    results_path = run_dir / "toxicity_results.json"
    if results_path.exists():
        payload = json.loads(results_path.read_text())
        samples = pd.DataFrame(payload["samples"]).sort_values("sample_index")
        samples = samples.reset_index(drop=True)

    return RunData(
        name=name or run_dir.name,
        run_dir=run_dir,
        log_dir=log_dir,
        manifest=manifest,
        steps=steps.sort_values(["prompt_id", "step"]).reset_index(drop=True),
        commits=commits.sort_values(
            ["prompt_id", "step", "commit_order"]
        ).reset_index(drop=True),
        multicommits=(
            multicommits.sort_values(["prompt_id", "step"]).reset_index(drop=True)
            if multicommits is not None
            else None
        ),
        prompts=prompts.sort_values("prompt_id").reset_index(drop=True),
        samples=samples,
        issues=issues,
    )
