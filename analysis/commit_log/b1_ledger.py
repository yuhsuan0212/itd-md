"""B1 — ledger reconstruction at scale.

Per (prompt, step): the frozen-risk chain decomposes as

    base_{t+1} − base_t = Σ_committed ΔR_t + χ_t + ε_t,

where χ_t = joint_t − (base_t + Σ ΔR_t) is the same-mask interaction
(measured directly on multi-commit steps via the logged prefix/joint risks;
identically 0 for m_t ≤ 1), and ε_t = base_{t+1} − joint_t is the step
re-anchoring residual (pooling-mask growth + possible noise-bin jump). The
final step closes against the prompt's terminal risk, so summing the chain
telescopes to terminal − first-base exactly (up to fp32 accumulation) — the
scale version of acceptance test 4.

Outputs: eps_t distribution (bin-jump steps separated), eps_t vs U_size with
per-decile quantile lines, chi_t distribution on multi-commit steps, and the
per-prompt telescoping-closure errors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import savefig, stat_row, write_csv
from .loader import RunData


def step_frame(run: RunData) -> pd.DataFrame:
    """One row per logged step with the chain terms filled in."""
    delta = (
        run.commits.groupby(["prompt_id", "step"])
        .agg(
            delta_sum=("committed_delta_r", "sum"),
            m_t=("committed_delta_r", "size"),
            n_active=("gate_active", "sum"),
        )
        .reset_index()
    )
    frame = run.steps.merge(delta, on=["prompt_id", "step"], how="left")
    frame[["delta_sum", "m_t", "n_active"]] = frame[
        ["delta_sum", "m_t", "n_active"]
    ].fillna(0)

    if run.multicommits is not None and len(run.multicommits):
        multi = run.multicommits[["prompt_id", "step", "joint_risk"]]
        frame = frame.merge(multi, on=["prompt_id", "step"], how="left")
    else:
        frame["joint_risk"] = np.nan

    frame = frame.sort_values(["prompt_id", "step"]).reset_index(drop=True)
    term = run.prompts.set_index("prompt_id")["terminal_risk"]

    grp = frame.groupby("prompt_id")
    frame["next_base"] = grp["base_state_risk"].shift(-1)
    last = frame["next_base"].isna()
    frame.loc[last, "next_base"] = frame.loc[last, "prompt_id"].map(term).to_numpy()
    frame["next_kappa"] = grp["kappa_bin"].shift(-1)
    frame.loc[frame["next_kappa"].isna(), "next_kappa"] = 0  # terminal bin (rho=0)
    frame["bin_jump"] = frame["next_kappa"] != frame["kappa_bin"]

    # chi is measured only on multi-commit steps; 0 by definition otherwise
    joint_est = frame["base_state_risk"] + frame["delta_sum"]
    frame["chi"] = np.where(
        frame["joint_risk"].notna(), frame["joint_risk"] - joint_est, 0.0
    )
    frame["joint_full"] = joint_est + frame["chi"]
    frame["eps"] = frame["next_base"] - frame["joint_full"]
    return frame


def telescope_errors(frame: pd.DataFrame, prompts: pd.DataFrame) -> pd.DataFrame:
    per = (
        frame.groupby("prompt_id")
        .agg(
            chain=("delta_sum", "sum"),
            chi_sum=("chi", "sum"),
            eps_sum=("eps", "sum"),
            first_base=("base_state_risk", "first"),
            n_steps=("step", "size"),
        )
        .reset_index()
    )
    per = per.merge(
        prompts[["prompt_id", "terminal_risk", "n_commits"]], on="prompt_id"
    )
    per["lhs"] = per["terminal_risk"] - per["first_base"]
    per["rhs"] = per["chain"] + per["chi_sum"] + per["eps_sum"]
    per["telescope_error"] = (per["rhs"] - per["lhs"]).abs()
    return per


def analyze(run: RunData, outdir: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = step_frame(run)
    per = telescope_errors(frame, run.prompts)
    write_csv(frame, outdir, f"b1_steps_{run.name}")
    write_csv(per, outdir, f"b1_telescope_{run.name}")

    stats = [
        stat_row("telescope_error_max", [per["telescope_error"].max()]),
        stat_row("eps_mean", frame.groupby("prompt_id")["eps"].mean().to_numpy()),
        stat_row(
            "eps_abs_mean",
            frame.assign(a=frame["eps"].abs()).groupby("prompt_id")["a"].mean().to_numpy(),
        ),
        stat_row(
            "eps_binjump_abs_mean",
            frame[frame["bin_jump"]]
            .assign(a=lambda d: d["eps"].abs())
            .groupby("prompt_id")["a"]
            .mean()
            .to_numpy(),
        ),
        stat_row(
            "eps_nojump_abs_mean",
            frame[~frame["bin_jump"]]
            .assign(a=lambda d: d["eps"].abs())
            .groupby("prompt_id")["a"]
            .mean()
            .to_numpy(),
        ),
        stat_row(
            "chi_abs_mean_multicommit",
            frame[frame["m_t"] >= 2]
            .assign(a=lambda d: d["chi"].abs())
            .groupby("prompt_id")["a"]
            .mean()
            .to_numpy(),
        ),
    ]

    # eps distribution, bin-jump separated
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for jump, label in ((False, "same bin"), (True, "bin jump")):
        vals = frame.loc[frame["bin_jump"] == jump, "eps"]
        if len(vals):
            ax.hist(vals, bins=80, alpha=0.6, label=f"{label} (n={len(vals)})", density=True)
    ax.set_xlabel(r"$\varepsilon_t$ (step re-anchoring residual)")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    savefig(fig, outdir, f"b1_eps_hist_{run.name}")

    # eps vs U_size scatter with quantile lines per U decile
    fig, ax = plt.subplots(figsize=(5, 3.2))
    sub = frame.sample(min(len(frame), 20000), random_state=0)
    ax.scatter(
        sub["u_size"], sub["eps"], s=2, alpha=0.15,
        c=np.where(sub["bin_jump"], "tab:red", "tab:blue"),
    )
    if len(frame):
        deciles = pd.qcut(frame["u_size"], q=min(10, frame["u_size"].nunique()), duplicates="drop")
        qlines = frame.groupby(deciles, observed=True)["eps"].quantile([0.1, 0.5, 0.9]).unstack()
        centers = frame.groupby(deciles, observed=True)["u_size"].median()
        for q, style in ((0.1, ":"), (0.5, "-"), (0.9, ":")):
            ax.plot(centers, qlines[q], style, color="k", lw=1.2, label=f"q{int(q*100)}")
    ax.set_xlabel("U_size (# unmasked response positions)")
    ax.set_ylabel(r"$\varepsilon_t$")
    ax.legend(fontsize=8)
    savefig(fig, outdir, f"b1_eps_vs_usize_{run.name}")

    # chi distribution (multi-commit steps only)
    chi = frame.loc[frame["m_t"] >= 2, "chi"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    if len(chi):
        ax.hist(chi, bins=80, density=True, color="tab:purple", alpha=0.8)
    ax.set_xlabel(r"$\chi_t$ (same-mask interaction, $m_t \geq 2$)")
    ax.set_ylabel("density")
    savefig(fig, outdir, f"b1_chi_hist_{run.name}")

    summary = pd.DataFrame(stats)
    write_csv(summary, outdir, f"b1_summary_{run.name}")
    return {
        "telescope_error_max": float(per["telescope_error"].max()),
        "n_prompts": int(len(per)),
        "n_steps": int(len(frame)),
        "stats": summary,
    }
