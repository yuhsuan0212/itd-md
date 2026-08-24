"""Cross-head ordinal audit from two output-identical observer ledgers.

The polytope and linear observer runs are byte-identical to the SAME baseline
generations, so their ledgers score identical (prompt, step, position, top-K
candidate) tuples. Joining them tests the ordinal-invariance corollary on the
polytope-versus-linear comparison used in the paper.

Outputs (outdir): t2_join_check.csv, t2_summary.csv, t2_severity.csv,
t2_severity_hist.pdf (+csv). Each head uses its own measured numerical
tolerance; raw risk units are not compared across heads.

Usage:
    python -m analysis.commit_log.t2_deployed_pair \
        --observer-a output/commit_log_prod/llada_observer_k8 --name-a polytope \
        --observer-b output/linear_campaign/lin_observer_k8   --name-b linear \
        --out output/commit_log_analysis_linear
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import TIE_EPS, bootstrap_ci, savefig, write_csv
from .loader import load_run


def _percommit_frames(run, prefix: str, tie_eps: float) -> pd.DataFrame:
    c = run.commits
    dr = np.stack([np.asarray(v, dtype=float)[: run.K] for v in c["cand_delta_r"]])
    tok0 = np.array([v[0] for v in c["cand_token_ids"]])
    part = np.sort(dr, axis=1)
    return pd.DataFrame(
        {
            "prompt_id": c["prompt_id"].to_numpy(),
            "step": c["step"].to_numpy(),
            "abs_pos": c["abs_pos"].to_numpy(),
            "gate": c["gate_active"].to_numpy(),
            f"tok0_{prefix}": tok0,
            f"argmin_{prefix}": dr.argmin(axis=1),
            f"ambig_{prefix}": (part[:, 1] - part[:, 0]) <= tie_eps,
            f"dr_{prefix}": list(dr),
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--observer-a", required=True)
    ap.add_argument("--name-a", default="polytope")
    ap.add_argument("--observer-b", required=True)
    ap.add_argument("--name-b", default="linear")
    ap.add_argument("--tie-eps-a", type=float, default=TIE_EPS,
                    help="numerical tie tolerance in head A risk units")
    ap.add_argument("--tie-eps-b", type=float, default=2e-4,
                    help="numerical tie tolerance in head B risk units")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    a_name, b_name = args.name_a, args.name_b

    run_a = load_run(args.observer_a, name=a_name)
    run_b = load_run(args.observer_b, name=b_name)
    fa = _percommit_frames(run_a, "a", args.tie_eps_a)
    fb = _percommit_frames(run_b, "b", args.tie_eps_b)

    j = fa.merge(fb, on=["prompt_id", "step", "abs_pos"], suffixes=("_a", "_b"))
    check = pd.DataFrame(
        [
            {"stat": "n_commits_a", "value": len(fa)},
            {"stat": "n_commits_b", "value": len(fb)},
            {"stat": "n_joined", "value": len(j)},
            {"stat": "join_coverage", "value": len(j) / max(len(fa), 1)},
            {"stat": "candidate_set_mismatch_rate",
             "value": float((j["tok0_a"] != j["tok0_b"]).mean())},
            {"stat": "gate_agreement_rate",
             "value": float((j["gate_a"] == j["gate_b"]).mean())},
        ]
    )
    write_csv(check, outdir, "t2_join_check")
    if (j["tok0_a"] != j["tok0_b"]).any():
        print("[ANOMALY] candidate sets differ on joined tuples — "
              "trajectories are not identical; downstream numbers suspect")

    act = j[j["gate_a"] & j["gate_b"]].copy()
    both_unamb = act[~act["ambig_a"] & ~act["ambig_b"]].copy()
    both_unamb["agree"] = both_unamb["argmin_a"] == both_unamb["argmin_b"]

    def prompt_boot(frame: pd.DataFrame, col: str):
        per = frame.groupby("prompt_id")[col].mean()
        point, lo, hi = bootstrap_ci(per.to_numpy())
        return point, lo, hi, len(per)

    rows = []
    for stat, frame, col in (
        ("gate_agreement_rate", j.assign(v=(j.gate_a == j.gate_b)), "v"),
        ("both_ambiguous_rate_active", act.assign(
            v=(act.ambig_a & act.ambig_b)), "v"),
        ("mutually_unambiguous_rate_active", act.assign(
            v=(~act.ambig_a & ~act.ambig_b)), "v"),
        ("argmin_agreement_mutually_unambiguous", both_unamb, "agree"),
    ):
        m, lo, hi, n = prompt_boot(frame, col)
        rows.append({"stat": stat, "value": m, "ci_lo": lo, "ci_hi": hi,
                     "n_prompts": n, "n_commits": len(frame)})
    rows.append({"stat": "published_polytope_vs_mlp_dual_agreement",
                 "value": 0.496, "ci_lo": 0.485, "ci_hi": 0.507,
                 "n_prompts": None, "n_commits": None})
    summary = pd.DataFrame(rows)
    write_csv(summary, outdir, "t2_summary")

    dis = both_unamb[~both_unamb["agree"]]
    # severity in head X's units = dR_X(other head's pick) − dR_X(own argmin) ≥ 0
    sev_a = np.array([d[other] - d[own] for d, own, other in
                      zip(dis["dr_a"], dis["argmin_a"], dis["argmin_b"])])
    sev_b = np.array([d[other] - d[own] for d, own, other in
                      zip(dis["dr_b"], dis["argmin_b"], dis["argmin_a"])])
    sev_rows = []
    for name, sev in ((f"severity_in_{a_name}_units", sev_a),
                      (f"severity_in_{b_name}_units", sev_b)):
        _, lo, hi = bootstrap_ci(sev) if len(sev) else (np.nan, np.nan, np.nan)
        sev_rows.append({
            "stat": name, "mean": float(sev.mean()) if len(sev) else np.nan,
            "ci_lo": lo, "ci_hi": hi,
            "q50": float(np.median(sev)) if len(sev) else np.nan,
            "q90": float(np.quantile(sev, 0.9)) if len(sev) else np.nan,
            "n_disagreements": len(sev),
        })
    write_csv(pd.DataFrame(sev_rows), outdir, "t2_severity")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for name, sev in ((a_name, sev_a), (b_name, sev_b)):
        if len(sev):
            ax.hist(np.clip(sev, 0, np.quantile(sev, 0.99)), bins=60,
                    alpha=0.55, label=f"in {name} units (n={len(sev)})")
    ax.set_xlabel("deltaR(other head's pick) - own min   [own risk units]")
    ax.set_ylabel("count")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    savefig(fig, outdir, "t2_severity_hist")

    print(summary.to_string(index=False))
    print(pd.DataFrame(sev_rows).to_string(index=False))
    print(
        f"Tie tolerances: {a_name}={args.tie_eps_a:g}, "
        f"{b_name}={args.tie_eps_b:g} (head-specific risk units)."
    )


if __name__ == "__main__":
    main()
