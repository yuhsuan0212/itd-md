"""T1 (offline half) — recompute every eps-sensitive statistic under the
linear head's OWN measured floor eps_lin (polytope side stays at 0.044).

Outputs t1_eps_recompute.csv in --out. Statistics:
  - wakeful fraction (top-2 |dR| margin > eps) for linear steered K4/K8 and
    linear observer (base), at eps_lin vs 0.044;
  - trap stats at K=4 (min dR > eps over shortlist, active commits): frac
    prompts with >=1 trap + mean count among hit, at eps_lin vs 0.044;
  - T2 join with asymmetric ties (linear ties at eps_lin, polytope at 0.044):
    mutually-unambiguous rate + argmin agreement;
  - sub-band decomposition of the strict all-risky coverage gap: share of
    linear strict-all-risky commits whose min dR lies in (0, eps_lin] and
    (0, 0.044].

Usage:
    python -m analysis.commit_log.t1_eps_recompute --eps-lin <measured> \
        --out output/commit_log_analysis_linear
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import TIE_EPS, bootstrap_ci, write_csv
from .loader import load_run

LIN_K4 = "output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K4_log"
LIN_K8 = "output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K8_log"
LIN_OBS = "output/linear_campaign/lin_observer_k8"
POLY_OBS = "output/commit_log_prod/llada_observer_k8"


def _dr_matrix(run):
    c = run.commits
    dr = np.stack([np.asarray(v, dtype=float)[: run.K] for v in c["cand_delta_r"]])
    return c, dr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps-lin", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    outdir = Path(args.out)
    eps_lin = float(args.eps_lin)
    rows = []

    def add(stat, per_prompt_vals, n_commits=None):
        point, lo, hi = bootstrap_ci(np.asarray(per_prompt_vals, dtype=float))
        rows.append({"stat": stat, "value": point, "ci_lo": lo, "ci_hi": hi,
                     "n_prompts": len(per_prompt_vals),
                     "n_commits": n_commits, "eps_lin": eps_lin})

    # 1) wakeful fractions at both eps values
    for name, path in (("lin_steered_K4", LIN_K4), ("lin_steered_K8", LIN_K8),
                       ("lin_observer_K8", LIN_OBS)):
        run = load_run(path, name=name)
        c, dr = _dr_matrix(run)
        act = c["gate_active"].to_numpy()
        part = np.sort(dr, axis=1)
        margin = part[:, 1] - part[:, 0]
        pid = c["prompt_id"].to_numpy()
        for eps, tag in ((eps_lin, "epslin"), (TIE_EPS, "eps044")):
            f = pd.DataFrame({"prompt_id": pid[act], "w": margin[act] > eps})
            add(f"wakeful_frac_{name}_{tag}",
                f.groupby("prompt_id")["w"].mean().to_numpy(), int(act.sum()))
        if name == "lin_steered_K4":
            # 2) trap stats + 4) sub-band decomposition on the K=4 ledger
            mins = dr.min(axis=1)
            for eps, tag in ((eps_lin, "epslin"), (TIE_EPS, "eps044")):
                trap = pd.DataFrame({"prompt_id": pid[act],
                                     "t": mins[act] > eps})
                per = trap.groupby("prompt_id")["t"].sum()
                add(f"trap_frac_prompts_{tag}", (per > 0).astype(float).to_numpy())
                hit = per[per > 0]
                rows.append({"stat": f"trap_mean_count_among_hit_{tag}",
                             "value": float(hit.mean()), "ci_lo": np.nan,
                             "ci_hi": np.nan, "n_prompts": len(hit),
                             "n_commits": int(per.sum()), "eps_lin": eps_lin})
            strict = (mins > 0) & act
            n_strict = int(strict.sum())
            for eps, tag in ((eps_lin, "epslin"), (TIE_EPS, "eps044")):
                share = float(((mins[strict] <= eps)).mean()) if n_strict else np.nan
                rows.append({"stat": f"strict_allrisky_share_below_{tag}",
                             "value": share, "ci_lo": np.nan, "ci_hi": np.nan,
                             "n_prompts": None, "n_commits": n_strict,
                             "eps_lin": eps_lin})

    # 3) T2 join with asymmetric eps
    ra = load_run(POLY_OBS, name="poly_obs")
    rb = load_run(LIN_OBS, name="lin_obs")
    ca, da = _dr_matrix(ra)
    cb, db = _dr_matrix(rb)
    fa = pd.DataFrame({"prompt_id": ca["prompt_id"], "step": ca["step"],
                       "abs_pos": ca["abs_pos"], "gate": ca["gate_active"],
                       "argmin_a": da.argmin(axis=1),
                       "amb_a": (np.sort(da, 1)[:, 1] - np.sort(da, 1)[:, 0]) <= TIE_EPS})
    fb = pd.DataFrame({"prompt_id": cb["prompt_id"], "step": cb["step"],
                       "abs_pos": cb["abs_pos"],
                       "argmin_b": db.argmin(axis=1),
                       "amb_b_lin": (np.sort(db, 1)[:, 1] - np.sort(db, 1)[:, 0]) <= eps_lin,
                       "amb_b_044": (np.sort(db, 1)[:, 1] - np.sort(db, 1)[:, 0]) <= TIE_EPS})
    j = fa.merge(fb, on=["prompt_id", "step", "abs_pos"])
    act = j[j["gate"]]
    for bcol, tag in (("amb_b_lin", "epslin"), ("amb_b_044", "eps044")):
        mu = act[~act["amb_a"] & ~act[bcol]]
        f = mu.assign(v=(mu.argmin_a == mu.argmin_b))
        add(f"t2_mut_unambig_rate_{tag}",
            act.assign(v=~act.amb_a & ~act[bcol]).groupby("prompt_id")["v"].mean().to_numpy(),
            len(act))
        add(f"t2_argmin_agreement_{tag}",
            f.groupby("prompt_id")["v"].mean().to_numpy(), len(mu))

    df = pd.DataFrame(rows)
    write_csv(df, outdir, "t1_eps_recompute")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
