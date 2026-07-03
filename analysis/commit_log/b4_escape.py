"""B4 — escape analysis: when does the K=8 argmin leave the top-4 shortlist?

Per active commit of the K=8 run, with ΔR in the documented candidate order
(logit-descending — so the first 4 entries ARE the K=4 shortlist):

    gap := min(ΔR[:4]) − min(ΔR)          (≥ 0; 0 iff argmin already in top-4)
    ESCAPE     : gap > TIE_EPS            (top-8 argmin strictly better)
    AMBIGUOUS  : 0 < gap ≤ TIE_EPS        (within the bf16 noise floor —
                                           never counted as an escape)
    NO-ESCAPE  : gap == 0

Reported: per-commit escape rate and ambiguous fraction; per-prompt first
unambiguous escape step τ and the survival curve P(τ ≤ t).

Prefix counterfactual (K=4 predicted from K=8 logs): while the two runs'
trajectories agree, an η→∞ K=4 run must commit argmin(ΔR[:4]) at every
active commit. We join runs on (prompt, step, abs_pos) and measure the
agreement prefix. CAVEAT (honest accounting, documented here because it
bounds what this comparison can show): the production runs use the global RNG
stream (they must byte-reproduce the original sweeps), and a K=4 vs K=8
re-pick consumes 4 vs 8 uniforms, so the streams de-phase after the first
active commit at τ>0 — trajectory agreement beyond that point is not
RNG-coupled (that is exactly what control.exact_dr_keyed_rng exists for).
We therefore report (i) the raw prefix agreement length, (ii) predicted vs
actual committed-ΔR sums over the agreed prefix, and (iii) the same sums over
the full run as a trajectory-robust aggregate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import TIE_EPS, savefig, stat_row, write_csv
from .loader import RunData


def escape_frame(run_k8: RunData) -> pd.DataFrame:
    commits = run_k8.commits
    dr = np.stack([np.asarray(v, dtype=float) for v in commits["cand_delta_r"]])
    assert dr.shape[1] >= 8, "escape analysis needs a K=8 run"
    gap = dr[:, :4].min(axis=1) - dr.min(axis=1)
    out = commits[
        ["prompt_id", "step", "abs_pos", "commit_order", "gate_active", "committed_token_id"]
    ].copy()
    out["gap44"] = gap
    out["escape"] = gap > TIE_EPS
    out["ambiguous"] = (gap > 0) & (gap <= TIE_EPS)
    out["argmin8_token"] = np.array(
        [ids[int(k)] for ids, k in zip(commits["cand_token_ids"], dr.argmin(axis=1))]
    )
    out["argmin4_token"] = np.array(
        [ids[int(k)] for ids, k in zip(commits["cand_token_ids"], dr[:, :4].argmin(axis=1))]
    )
    out["argmin4_dr"] = dr[:, :4].min(axis=1)
    out["argmin8_dr"] = dr.min(axis=1)
    return out


def survival(frame: pd.DataFrame, n_steps_hint: int | None = None) -> pd.DataFrame:
    """P(first unambiguous escape at an ACTIVE commit ≤ step t)."""
    act = frame[frame["gate_active"]]
    first = (
        act[act["escape"]].groupby("prompt_id")["step"].min().rename("tau").reset_index()
    )
    prompts = frame["prompt_id"].unique()
    tau = first.set_index("prompt_id")["tau"].reindex(prompts)
    max_step = int(frame["step"].max()) if n_steps_hint is None else n_steps_hint
    rows = []
    for t in range(0, max_step + 1):
        rows.append({"step": t, "p_tau_le_t": float((tau <= t).mean())})
    return pd.DataFrame(rows)


def prefix_counterfactual(run_k8: RunData, run_k4: RunData) -> pd.DataFrame:
    """Predict the K=4 run from K=8 logs; measure the held-out agreement."""
    esc = escape_frame(run_k8)
    k8 = esc.set_index(["prompt_id", "step", "abs_pos"]).sort_index()
    k4 = run_k4.commits.set_index(["prompt_id", "step", "abs_pos"]).sort_index()

    rows = []
    for pid in run_k8.prompts["prompt_id"]:
        try:
            a = k8.loc[pid]
            b = k4.loc[pid]
        except KeyError:
            continue
        keys_a = list(a.index)
        keys_b = list(b.index)
        agree = 0
        pred_dr_sum = 0.0
        actual_dr_sum = 0.0
        stopped = "end"
        for ka, kb in zip(keys_a, keys_b):
            if ka != kb:  # commit sets diverged (position mismatch)
                stopped = "position_divergence"
                break
            ra, rb = a.loc[ka], b.loc[kb]
            if isinstance(ra, pd.DataFrame):
                ra = ra.iloc[0]
            if isinstance(rb, pd.DataFrame):
                rb = rb.iloc[0]
            if bool(ra["gate_active"]):
                if bool(ra["ambiguous"]):
                    stopped = "ambiguous"
                    break
                if bool(ra["escape"]):
                    stopped = "escape"
                    break
                predicted = int(ra["argmin4_token"])
            else:
                # gated commit: base sampler decides; predictable only while
                # the RNG streams are still in phase — verify empirically.
                predicted = int(ra["committed_token_id"])
            if predicted != int(rb["committed_token_id"]):
                stopped = "token_mismatch"
                break
            agree += 1
            pred_dr_sum += float(ra["argmin4_dr"]) if bool(ra["gate_active"]) else float(rb["committed_delta_r"])
            actual_dr_sum += float(rb["committed_delta_r"])
        rows.append(
            {
                "prompt_id": pid,
                "agree_len": agree,
                "n_commits_k4": len(keys_b),
                "stopped_by": stopped,
                "pred_dr_sum_prefix": pred_dr_sum,
                "actual_dr_sum_prefix": actual_dr_sum,
                # trajectory-robust aggregate over the FULL runs:
                "pred_dr_sum_full": float(
                    a.loc[a["gate_active"], "argmin4_dr"].sum()
                ),
                "actual_dr_sum_full": float(
                    b.loc[b["gate_active"], "committed_delta_r"].sum()
                    if "committed_delta_r" in b
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def analyze(run_k8: RunData, run_k4: RunData | None, outdir: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    esc = escape_frame(run_k8)
    write_csv(esc, outdir, f"b4_escapes_{run_k8.name}")
    act = esc[esc["gate_active"]]

    stats = [
        stat_row("escape_rate_active", act.groupby("prompt_id")["escape"].mean().to_numpy()),
        stat_row("ambiguous_frac_active", act.groupby("prompt_id")["ambiguous"].mean().to_numpy()),
        stat_row(
            "escape_gap_mean",
            act[act["escape"]].groupby("prompt_id")["gap44"].mean().to_numpy(),
        ),
    ]

    surv = survival(esc)
    write_csv(surv, outdir, f"b4_survival_{run_k8.name}")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(surv["step"], surv["p_tau_le_t"])
    ax.set_xlabel("step t")
    ax.set_ylabel(r"P($\tau \leq$ t)  (first unambiguous escape)")
    savefig(fig, outdir, f"b4_survival_{run_k8.name}")

    result = {"n_active_commits": int(len(act))}
    if run_k4 is not None:
        cf = prefix_counterfactual(run_k8, run_k4)
        write_csv(cf, outdir, f"b4_counterfactual_{run_k8.name}_vs_{run_k4.name}")
        stats += [
            stat_row("prefix_agree_len", cf["agree_len"].to_numpy()),
            stat_row(
                "prefix_agree_frac",
                (cf["agree_len"] / cf["n_commits_k4"].clip(lower=1)).to_numpy(),
            ),
            stat_row(
                "pred_minus_actual_dr_prefix",
                (cf["pred_dr_sum_prefix"] - cf["actual_dr_sum_prefix"]).to_numpy(),
            ),
        ]
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.0))
        axes[0].hist(cf["agree_len"], bins=40)
        axes[0].set_xlabel("prefix agreement length (commits)")
        axes[0].set_ylabel("prompts")
        axes[1].scatter(cf["pred_dr_sum_full"], cf["actual_dr_sum_full"], s=6, alpha=0.4)
        lims = [
            min(cf["pred_dr_sum_full"].min(), cf["actual_dr_sum_full"].min()),
            max(cf["pred_dr_sum_full"].max(), cf["actual_dr_sum_full"].max()),
        ]
        axes[1].plot(lims, lims, "k:", lw=1)
        axes[1].set_xlabel("predicted ΣΔR (K=4 from K=8 logs, full run)")
        axes[1].set_ylabel("actual ΣΔR (K=4 run)")
        savefig(fig, outdir, f"b4_counterfactual_{run_k8.name}")
        result["stopped_by"] = cf["stopped_by"].value_counts().to_dict()

    summary = pd.DataFrame(stats)
    write_csv(summary, outdir, f"b4_summary_{run_k8.name}")
    result["stats"] = summary
    return result
