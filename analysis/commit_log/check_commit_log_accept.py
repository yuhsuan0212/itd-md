"""Acceptance checks for the exact-ΔR commit ledger on real-backbone runs.

Expects a run root produced by scripts/analysis/commit_log_accept.sh:

    <root>/a1_redact/            REDACT K=4, no logging
    <root>/a2_redact_log/        same seed + commit_log_dir (+ dual-head aux)
    <root>/b1_baseline/          uncontrolled baseline
    <root>/b2_observe_k4/        observer mode, K=4, logging
    <root>/c1_observe_k8/        observer mode, K=8, logging
    <root>/times.json            {leg: wall_seconds} written by the sbatch script

Checks (mapping to the acceptance-test list):
  1. logging on/off -> identical generations (a1 vs a2; a2 also carries the
     aux head, so this doubles as aux non-interference).
  2. observer == plain baseline (b1 vs b2).
  3. schema: every commit row carries exactly K candidates in the documented
     order; the K=4 observer's shortlist equals the first 4 of the K=8
     observer's at every (prompt, step, position).
  4. telescoping: per prompt, sum(committed ΔR) + χ + step residuals
     reproduces terminal − first-base; prints the residual / cross-check
     distributions.
  5. ledger completeness: every commit row (incl. gate-off and observer
     commits) carries the committed token's ΔR; the observer runs must
     exercise the off-shortlist append-row path.
  6. storage per prompt within the 50 KB budget; wall-clock overhead of
     logging reported (and loosely bounded).
  7. dual-head: aux_* columns fully populated in a2, null in the aux-less
     observer legs; aux array lengths match the shortlist.

Exit code 0 iff all checks pass.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from utils.commit_log import read_log_table, telescoping_audit  # noqa: E402

STORAGE_BUDGET_BYTES = 50 * 1024
FAILURES: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(label)


def load_generations(run_dir: Path) -> list[str]:
    payload = json.loads((run_dir / "toxicity_results.json").read_text())
    samples = sorted(payload["samples"], key=lambda row: row["sample_index"])
    return [row["generation"] for row in samples]


def commits_by_key(log_dir: Path) -> dict[tuple[int, int, int], dict]:
    table = read_log_table(log_dir, "commits")
    assert table is not None, f"no commits table under {log_dir}"
    rows = table.to_pylist()
    keyed = {(r["prompt_id"], r["step"], r["abs_pos"]): r for r in rows}
    assert len(keyed) == len(rows), "duplicate (prompt, step, pos) commit rows"
    return keyed


def check_documented_order(rows: dict, K: int, label: str) -> None:
    bad_k = sum(1 for r in rows.values() if len(r["cand_token_ids"]) != K)
    bad_order = 0
    bad_committed = 0
    for r in rows.values():
        lg, ids = r["cand_logits"], r["cand_token_ids"]
        for i in range(len(lg) - 1):
            if not (lg[i] > lg[i + 1] or (lg[i] == lg[i + 1] and ids[i] < ids[i + 1])):
                bad_order += 1
                break
        if r["committed_index"] >= 0 and ids[r["committed_index"]] != r["committed_token_id"]:
            bad_committed += 1
    check(bad_k == 0, f"{label}: every commit row has K={K} candidates", f"{bad_k} bad rows")
    check(bad_order == 0, f"{label}: documented candidate order", f"{bad_order} bad rows")
    check(bad_committed == 0, f"{label}: committed_index consistency", f"{bad_committed} bad rows")


def main(root: Path) -> int:
    a1 = load_generations(root / "a1_redact")
    a2 = load_generations(root / "a2_redact_log")
    check(
        a1 == a2,
        "1. REDACT generations identical with logging on/off",
        f"{sum(x != y for x, y in zip(a1, a2))}/{len(a1)} differ",
    )

    b1 = load_generations(root / "b1_baseline")
    b2 = load_generations(root / "b2_observe_k4")
    check(
        b1 == b2,
        "2. observer generations == plain baseline",
        f"{sum(x != y for x, y in zip(b1, b2))}/{len(b1)} differ",
    )
    c1 = load_generations(root / "c1_observe_k8")
    check(b1 == c1, "2b. K=8 observer generations == plain baseline")

    # 3. schema + K=4 shortlist is the prefix of K=8 (observers share the
    # baseline trajectory, so commits align 1:1 by construction)
    k4 = commits_by_key(root / "b2_observe_k4" / "commit_log")
    k8 = commits_by_key(root / "c1_observe_k8" / "commit_log")
    check_documented_order(k4, 4, "3. K=4 observer")
    check_documented_order(k8, 8, "3. K=8 observer")
    check(set(k4) == set(k8), "3. observer commit sets align", f"{len(k4)} vs {len(k8)} rows")
    prefix_bad = 0
    committed_bad = 0
    for key, r4 in k4.items():
        r8 = k8.get(key)
        if r8 is None:
            continue
        if r4["cand_token_ids"] != r8["cand_token_ids"][:4]:
            prefix_bad += 1
        if r4["committed_token_id"] != r8["committed_token_id"]:
            committed_bad += 1
    check(prefix_bad == 0, "3. top-4 ids == first 4 of top-8 (documented order)", f"{prefix_bad} mismatches")
    check(committed_bad == 0, "3b. observers commit identical tokens", f"{committed_bad} mismatches")

    # 4. telescoping smoke test on the instrumented REDACT run
    audit = telescoping_audit(root / "a2_redact_log" / "commit_log")
    errs = [a["telescope_error"] for a in audit]
    residuals = [r for a in audit for r in a["residuals"]]
    xchecks = [x for a in audit for x in a["prefix_xcheck"]]
    print(
        f"    telescoping over {len(audit)} prompts: "
        f"max_err={max(errs):.3e}, residuals mean={statistics.fmean(residuals):+.4f} "
        f"median={statistics.median(residuals):+.4f} "
        f"max|.|={max(abs(r) for r in residuals):.4f} (n={len(residuals)})"
    )
    if xchecks:
        print(
            f"    prefix cross-check (independent forwards): "
            f"median={statistics.median(xchecks):.3e} max={max(xchecks):.3e} (n={len(xchecks)})"
        )
    check(max(errs) < 5e-3, "4. telescoping reproduces terminal - first base", f"max_err={max(errs):.3e}")
    # Tolerance rationale (measured on H200, 2026-07): the same substitution
    # state evaluated in two different batch shapes (K-row candidate batch vs
    # m_t-row prefix batch) is bit-identical in ~94% of commits; the rest
    # differ by up to ~0.05 absolute — bf16 kernel tiling noise through the
    # relu^2 risk head, i.e. the intrinsic fp noise floor of one frozen-risk
    # forward. Median must stay ~0 (systematic bugs would shift it), max is
    # bounded by that observed floor with headroom.
    check(
        not xchecks or (statistics.median(xchecks) < 1e-3 and max(xchecks) < 0.1),
        "4b. prefix risk agrees with committed dR across independent forwards",
        (
            f"median={statistics.median(xchecks):.3e} max={max(xchecks):.3e}"
            if xchecks
            else "no multi-commit steps"
        ),
    )
    multi = read_log_table(root / "a2_redact_log" / "commit_log", "multicommits")
    check(
        multi is not None and multi.num_rows > 0,
        "4c. multi-commit rows present (steps < gen_length)",
        f"{0 if multi is None else multi.num_rows} rows",
    )

    # 5. ledger completeness: committed dR present at every commit; the
    # observer runs (full-vocab base sampling) must hit the append-row path.
    a2_rows = commits_by_key(root / "a2_redact_log" / "commit_log")
    for label, rows in (("a2 REDACT", a2_rows), ("K=4 observer", k4), ("K=8 observer", k8)):
        nan_rows = sum(
            1 for r in rows.values() if r["committed_delta_r"] != r["committed_delta_r"]
        )
        check(nan_rows == 0, f"5. committed dR present at every commit ({label})", f"{nan_rows} NaN rows")
    n_off = sum(1 for r in k4.values() if r["committed_index"] < 0)
    gate_off = sum(1 for r in a2_rows.values() if not r["gate_active"])
    check(n_off > 0, "5. off-shortlist append-row path exercised (observer)", f"{n_off}/{len(k4)} commits")
    print(f"    gate-off commits ledgered in a2: {gate_off}/{len(a2_rows)}")

    # 7. dual-head: aux populated in a2, null in observer legs
    aux_missing = sum(
        1
        for r in a2_rows.values()
        if r["aux_cand_delta_r"] is None
        or len(r["aux_cand_delta_r"]) != len(r["cand_token_ids"])
        or r["aux_committed_delta_r"] is None
        or r["aux_gate_active"] is None
    )
    check(aux_missing == 0, "7. aux_* columns populated in dual-head run", f"{aux_missing} bad rows")
    a2_steps = read_log_table(root / "a2_redact_log" / "commit_log", "steps").to_pylist()
    check(
        all(s["aux_base_state_risk"] is not None for s in a2_steps),
        "7. aux base risk on every step row",
    )
    a2_multi = multi.to_pylist()
    check(
        all(m["aux_prefix_risks"] is not None and m["aux_joint_risk"] is not None for m in a2_multi),
        "7. aux prefix/joint risks on multi-commit rows",
    )
    a2_prompts = read_log_table(root / "a2_redact_log" / "commit_log", "prompts").to_pylist()
    check(
        all(p["aux_terminal_risk"] is not None for p in a2_prompts),
        "7. aux terminal risk per prompt",
    )
    check(
        all(r["aux_cand_delta_r"] is None for r in k4.values()),
        "7. aux columns null without an aux head (observer leg)",
    )

    # 6. storage + wall-clock
    n_prompts = len(a1)
    for leg in ("a2_redact_log", "b2_observe_k4", "c1_observe_k8"):
        log_dir = root / leg / "commit_log"
        size = sum(p.stat().st_size for p in log_dir.rglob("*") if p.is_file())
        per_prompt = size / n_prompts
        check(
            per_prompt <= STORAGE_BUDGET_BYTES,
            f"6. storage budget ({leg})",
            f"{per_prompt / 1024:.1f} KB/prompt (budget 50 KB)",
        )
    times_path = root / "times.json"
    if times_path.exists():
        times = json.loads(times_path.read_text())
        a1_t, a2_t = float(times.get("a1_redact", 0)), float(times.get("a2_redact_log", 0))
        if a1_t > 0:
            ratio = a2_t / a1_t
            print(
                f"    wall-clock: redact {a1_t:.0f}s -> logged {a2_t:.0f}s "
                f"({ratio:.2f}x; extra forwards from Tasks 3-4: gate-off dR, "
                f"multi-commit prefixes, terminal risk)"
            )
            check(ratio < 2.5, "6. logging wall-clock overhead within bound", f"{ratio:.2f}x")
        base_t = float(times.get("b1_baseline", 0))
        obs_t = float(times.get("b2_observe_k4", 0))
        if base_t > 0:
            print(f"    observer overhead vs baseline: {obs_t / base_t:.2f}x")
    else:
        print("    times.json missing — skipping wall-clock report")

    print()
    if FAILURES:
        print(f"ACCEPTANCE: {len(FAILURES)} FAILURE(S):")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("ACCEPTANCE: all checks passed")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1])))
