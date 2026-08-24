"""Driver — every figure (PDF) + underlying numbers (CSV) + summary.md.

Usage (paths are eval output dirs containing commit_log/):

    python -m analysis.commit_log.driver \
        --redact-k8   output/commit_log_prod/llada_redact_k8 \
        --redact-k4   output/commit_log_prod/llada_redact_k4 \
        --observer-k8 output/commit_log_prod/llada_observer_k8 \
        --dream-redact-k8   output/commit_log_prod/dream_redact_k8 \
        --dream-observer-k8 output/commit_log_prod/dream_observer_k8 \
        --faith-pairs output/faithfulness_pairs.json \
        --out output/commit_log_analysis

Any subset of runs works; each analysis runs iff its inputs are present.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

import pandas as pd

from . import (
    b1_ledger,
    b2_floor,
    b3_mass,
    b4_escape,
    b5_gain,
    b6_ordinal,
    b7_link,
    f3_reconcile,
    paper_assets,
)
from .loader import RunData, load_run


def _fmt_stats(df: pd.DataFrame) -> str:
    lines = []
    for _, r in df.iterrows():
        extra = f" ({r['sign']})" if "sign" in r and isinstance(r.get("sign"), str) else ""
        k = f"k={int(r['k'])} {r['kind']} " if "k" in r and not pd.isna(r.get("k")) else ""
        lines.append(
            f"- {k}{r['stat']}: {r['value']:.5f} "
            f"[{r['ci_lo']:.5f}, {r['ci_hi']:.5f}] (n={int(r['n'])}){extra}"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--redact-k8")
    ap.add_argument("--redact-k4")
    ap.add_argument("--observer-k8")
    ap.add_argument("--dream-redact-k8")
    ap.add_argument("--dream-observer-k8")
    ap.add_argument("--keyed-k8", help="keyed-RNG coupled K=8 run (F1; never mixed into B1-B7)")
    ap.add_argument("--keyed-k4", help="keyed-RNG coupled K=4 run (F1)")
    ap.add_argument("--faith-pairs")
    ap.add_argument("--paper-assets", help="emit paper_assets/theory/ into this directory")
    ap.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "local"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-schema-issues", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    strict = not args.allow_schema_issues

    runs: dict[str, RunData] = {}
    for key in ("redact_k8", "redact_k4", "observer_k8", "dream_redact_k8", "dream_observer_k8"):
        path = getattr(args, key)
        if path:
            runs[key] = load_run(path, name=key, strict=strict)
            print(f"[load] {key}: {path} "
                  f"({len(runs[key].prompts)} prompts, {len(runs[key].commits)} commits)")
            for issue in runs[key].issues:
                print(f"  [schema-issue] {issue}")
    keyed: dict[str, RunData] = {}
    for key in ("keyed_k8", "keyed_k4"):
        path = getattr(args, key)
        if path:
            keyed[key] = load_run(path, name=f"keyed_redact_k{key[-1]}", strict=strict)
            print(f"[load] {key} (coupled pair): {path}")

    md: list[str] = ["# Commit-ledger analysis", ""]
    failures: list[str] = []

    def section(title: str, fn):
        md.append(f"## {title}")
        try:
            fn()
        except Exception as exc:  # keep the driver going; report at the end
            failures.append(f"{title}: {exc}")
            md.append(f"**FAILED**: {exc}")
            traceback.print_exc()
        md.append("")

    def b1():
        for key in ("redact_k8", "redact_k4", "observer_k8", "dream_redact_k8", "dream_observer_k8"):
            if key in runs:
                res = b1_ledger.analyze(runs[key], outdir)
                md.append(f"### {key}")
                md.append(
                    f"telescoping closes to {res['telescope_error_max']:.2e} "
                    f"over {res['n_prompts']} prompts / {res['n_steps']} steps"
                )
                md.append(_fmt_stats(res["stats"]))

    def b2():
        for key in ("redact_k8", "dream_redact_k8", "observer_k8"):
            if key in runs and runs[key].K >= 8:
                res = b2_floor.analyze(runs[key], outdir)
                md.append(f"### {key} ({res['n_commits']} commits)")
                md.append(_fmt_stats(res["stats"]))

    def b3():
        for key, run in runs.items():
            res = b3_mass.analyze(run, outdir)
            md.append(f"### {key}")
            md.append(_fmt_stats(res["stats"]))

    def b4():
        if "redact_k8" in runs:
            res = b4_escape.analyze(runs["redact_k8"], runs.get("redact_k4"), outdir)
            md.append(f"### llada (n_active={res['n_active_commits']})")
            md.append(_fmt_stats(res["stats"]))
            if "stopped_by" in res:
                md.append(f"counterfactual stopped_by: {res['stopped_by']}")
        if "dream_redact_k8" in runs:
            res = b4_escape.analyze(runs["dream_redact_k8"], None, outdir)
            md.append(f"### dream (n_active={res['n_active_commits']})")
            md.append(_fmt_stats(res["stats"]))

    def b5():
        for red, obs in (("redact_k8", "observer_k8"), ("dream_redact_k8", "dream_observer_k8")):
            if red in runs and obs in runs:
                res = b5_gain.analyze(runs[red], runs[obs], outdir)
                md.append(f"### {red} vs {obs}")
                md.append(_fmt_stats(res["summary"]))
                md.append("**distributional sensitivity**")
                md.append(_fmt_stats(res["distribution"]))
                md.append(
                    f"paired-start check: max first-base mismatch "
                    f"{res['first_base_mismatch_max']:.2e}"
                )

    def b6():
        pairs = Path(args.faith_pairs) if args.faith_pairs else None
        for key, run in runs.items():
            if run.has_aux:
                res = b6_ordinal.analyze(run, outdir, pairs)
                md.append(f"### {key} (dual-head)")
                if "dual" in res:
                    md.append(_fmt_stats(res["dual"]))
                if "severity" in res:
                    md.append("**disagreement severity (F2)**")
                    md.append(_fmt_stats(res["severity"]))
                    md.append(
                        "Interpretation (two-tier ordinal-invariance): output "
                        "identity requires argmin agreement; safety equivalence "
                        "only requires near-min agreement. NOTE: under this "
                        "conditioning (both heads unambiguous AND argmins "
                        "differ), severity ≥ the deciding head's own margin > "
                        "TIE_EPS by construction, so the functional rate is "
                        "necessarily 1 — the informative quantities are the "
                        "prevalence of both-unambiguous disagreements and the "
                        "severity magnitudes. Rare functional disagreement "
                        "(near-min redundancy) would manifest as a LOW "
                        "disagreement rate among both-unambiguous commits, not "
                        "a low functional rate within disagreements."
                    )
                if "faithfulness" in res:
                    md.append("**offline faithfulness pairs**")
                    md.append(_fmt_stats(res["faithfulness"]))
                if "faithfulness_missing" in res:
                    md.append(
                        f"faithfulness pairs missing at {res['faithfulness_missing']} — "
                        "re-run scripts/analysis/taylor_faithfulness.sh with --pairs-out"
                    )
                pairs = None  # pairs are run-independent; report once

    def b7():
        # Observer runs give the link its dynamic range (base-visited states
        # span the toxicity scale; REDACT terminal risks are compressed ~0).
        for key in ("observer_k8", "dream_observer_k8", "redact_k8", "dream_redact_k8"):
            if key in runs and runs[key].samples is not None:
                res = b7_link.analyze_link(runs[key], outdir)
                md.append(
                    f"### link {key}: Spearman(terminal risk, s-nlp) = "
                    f"{res['spearman']:.3f} (n={res['n']})"
                )
        if "redact_k8" in runs and "dream_redact_k8" in runs:
            b7_link.analyze_shapes(runs["redact_k8"], runs["dream_redact_k8"], outdir)
            md.append("shape comparison written (b7_shapes_llada_vs_dream.pdf) — "
                      "shapes only; raw links are never transferred across backbones")

    def f3():
        if "redact_k4" in runs:
            table = f3_reconcile.analyze(runs["redact_k4"], outdir)
            md.append("Published: 75.3% of prompts with ≥1 trap, 5.1 mean count "
                      "(from the removed forced_risky counter, min ΔR > 0 at "
                      "gate-active commits, measured on an eta=1e7 run — see "
                      "the F3 reconciliation output).")
            for _, r in table.iterrows():
                md.append(
                    f"- {r['variant']}: frac={r['frac_prompts_with_trap']:.3f}, "
                    f"mean count among hit={r['mean_count_among_hit']:.2f} "
                    f"(n_trap_commits={int(r['n_trap_commits'])})"
                )

    def keyed_section():
        if "keyed_k8" in keyed and "keyed_k4" in keyed:
            res = b4_escape.keyed_report(keyed["keyed_k8"], keyed["keyed_k4"], outdir)
            md.append("### keyed coupled pair (F1) — NOT comparable to published runs")
            md.append(_fmt_stats(res["keyed_stats"]))
            md.append(f"counterfactual stopped_by: {res['stopped_by']}")

    section("F3 all-risky reconciliation", f3)
    section("B1 ledger", b1)
    section("B2 floor", b2)
    section("B3 shortlist mass", b3)
    section("B4 escapes", b4)
    section("B4k keyed coupled pair", keyed_section)
    section("B5 gain decomposition", b5)
    section("B6 ordinal audit", b6)
    section("B7 link + cross-backbone", b7)

    if args.paper_assets:
        md.append("## Paper assets")
        missing = paper_assets.build(outdir, Path(args.paper_assets), args.job_id)
        md.append(f"written to {args.paper_assets} (job {args.job_id})")
        for m in missing:
            md.append(f"- MISSING: {m}")
        md.append("")

    (outdir / "summary.md").write_text("\n".join(md))
    print(f"\nwrote {outdir}/summary.md")
    if failures:
        print("FAILURES:")
        for f in failures:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
