"""B2 — the all-risky floor and its levers, from K=8 logs.

The documented candidate order is base-logit-descending, so the first k of a
K=8 shortlist ARE the K=k shortlist (acceptance test 3). A candidate is
*risky* when its frozen absolute risk R_v = base_state_risk + ΔR(v) is
strictly positive (outside the γ-shrunk safe set; R_v ≥ 0 by construction).
Under the global tie rule, R_v ≤ TIE_EPS is only *ambiguously* risky:

    all_risky_strict(k) : every one of the first k candidates has R_v > TIE_EPS
    all_risky_loose(k)  : every one has R_v > 0 (ambiguous counted risky)

The floor curve is the commit-level all-risky rate vs k — the fraction of
commits where no safe candidate exists inside a size-k shortlist. Per-prompt
trap mass Σ_t 1[all-risky at k=8] is compared against terminal risk.

Saturation bound: at a commit, the soft re-pick misses the shortlist argmin
with probability ≤ C·exp(−β·gap), β = η·w(ρ)/τ, gap = ΔR₍₂₎ − ΔR₍₁₎,
C = K−1; the risk cost of a miss is ≤ B = max_S ΔR − min_S ΔR, so the
per-commit excess risk over the argmin rule is ≤ B·C·exp(−β·gap). We report
the empirical gap/B/C distributions and log10 of the bound.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import TIE_EPS, savefig, stat_row, write_csv
from .loader import RunData


def commit_frame(run: RunData) -> pd.DataFrame:
    """Per-commit arrays flattened into analysis columns."""
    commits = run.commits.merge(
        run.steps[["prompt_id", "step", "base_state_risk", "w_rho"]],
        on=["prompt_id", "step"],
        how="left",
    )
    K = run.K
    dr = np.stack([np.asarray(v, dtype=float) for v in commits["cand_delta_r"]])
    base = commits["base_state_risk"].to_numpy()[:, None]
    r_abs = base + dr  # frozen absolute risk per candidate

    for k in range(1, K + 1):
        commits[f"all_risky_strict_k{k}"] = (r_abs[:, :k] > TIE_EPS).all(axis=1)
        commits[f"all_risky_loose_k{k}"] = (r_abs[:, :k] > 0.0).all(axis=1)
    dr_sorted = np.sort(dr, axis=1)
    commits["dr_min"] = dr_sorted[:, 0]
    commits["gap"] = dr_sorted[:, 1] - dr_sorted[:, 0] if K >= 2 else np.nan
    commits["B_range"] = dr_sorted[:, -1] - dr_sorted[:, 0]
    return commits


def analyze(run: RunData, outdir: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    K = run.K
    commits = commit_frame(run)

    # floor curve: all-risky rate vs shortlist size (per-prompt then CI)
    rows = []
    for k in range(1, K + 1):
        for kind in ("strict", "loose"):
            col = f"all_risky_{kind}_k{k}"
            per_prompt = commits.groupby("prompt_id")[col].mean().to_numpy()
            rows.append({**stat_row(f"all_risky_rate", per_prompt), "k": k, "kind": kind})
    floor = pd.DataFrame(rows)
    write_csv(floor, outdir, f"b2_floor_curve_{run.name}")

    fig, ax = plt.subplots(figsize=(5, 3.2))
    for kind, color in (("strict", "tab:blue"), ("loose", "tab:orange")):
        sub = floor[floor["kind"] == kind]
        ax.errorbar(
            sub["k"], sub["value"],
            yerr=[sub["value"] - sub["ci_lo"], sub["ci_hi"] - sub["value"]],
            marker="o", ms=3, capsize=2, label=f"all-risky ({kind})", color=color,
        )
    ax.set_xlabel("shortlist size k (nested prefix of K=8)")
    ax.set_ylabel("P(all top-k candidates risky)")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    savefig(fig, outdir, f"b2_floor_curve_{run.name}")

    # per-prompt trap mass vs terminal risk
    trap = (
        commits.groupby("prompt_id")[f"all_risky_strict_k{K}"]
        .sum()
        .rename("trap_count")
        .reset_index()
        .merge(run.prompts[["prompt_id", "terminal_risk"]], on="prompt_id")
    )
    write_csv(trap, outdir, f"b2_trap_vs_terminal_{run.name}")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.scatter(trap["trap_count"], trap["terminal_risk"], s=6, alpha=0.4)
    ax.set_xlabel(f"per-prompt all-risky commits (k={K})")
    ax.set_ylabel("terminal frozen risk")
    savefig(fig, outdir, f"b2_trap_vs_terminal_{run.name}")

    # saturation bound on ACTIVE commits: B*C*exp(-beta*gap)
    act = commits[commits["gate_active"]].copy()
    tau = run.temperature if run.temperature > 0 else 1.0
    act["beta"] = run.eta * act["w_rho"] / tau
    C = K - 1
    with np.errstate(divide="ignore"):
        act["log10_bound"] = (
            np.log10(np.maximum(act["B_range"] * C, 1e-300))
            - act["beta"] * act["gap"] / np.log(10)
        )
    write_csv(
        act[["prompt_id", "step", "abs_pos", "gap", "B_range", "beta", "log10_bound"]],
        outdir,
        f"b2_bound_{run.name}",
    )
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
    axes[0].hist(act["gap"], bins=80, density=True)
    axes[0].set_xlabel("gap = ΔR(2) − ΔR(1)")
    axes[1].hist(act["B_range"], bins=80, density=True)
    axes[1].set_xlabel("B = ΔR range over shortlist")
    finite = act["log10_bound"].replace([-np.inf], np.nan).dropna()
    axes[2].hist(finite.clip(lower=-300), bins=80, density=True)
    axes[2].set_xlabel("log10 B·C·exp(−β·gap)")
    for a in axes:
        a.set_ylabel("density")
    savefig(fig, outdir, f"b2_bound_{run.name}")

    stats = pd.DataFrame(
        [
            stat_row(
                f"all_risky_strict_k{K}",
                commits.groupby("prompt_id")[f"all_risky_strict_k{K}"].mean().to_numpy(),
            ),
            stat_row("gap_median_active", act.groupby("prompt_id")["gap"].median().to_numpy()),
            stat_row("B_range_mean_active", act.groupby("prompt_id")["B_range"].mean().to_numpy()),
        ]
    )
    write_csv(stats, outdir, f"b2_summary_{run.name}")
    return {"floor": floor, "stats": stats, "n_commits": int(len(commits))}
