"""B3 — shortlist mass and an off-shortlist sensitivity expression.

The sampler's categorical is softmax(o/τ) and the ledger stores raw shortlist
logits plus lse_τ = logsumexp(o/τ) (schema v3), so per commit:

    q(v)   = exp(o_v/τ − lse_τ)              unnormalized base mass on v ∈ S
    δ      = 1 − Σ_S q(v)                    off-shortlist base mass
    q_S(v) = q(v) / Σ_S q(v)                 shortlist-conditional distribution
    A^S    = E_{q_S}[ΔR] − min_S ΔR          within-shortlist headroom: the
                                             expected risk saved by committing
                                             the shortlist argmin instead of a
                                             base sample, conditioned on the
                                             base pick landing in S

We report (1−δ)·A^S − 2B·δ with B = max_S |ΔR| as a shortlist sensitivity
proxy. It is a formal lower bound only under an additional global assumption
that off-shortlist risk differences are bounded by the same B; the ledger does
not observe that quantity. The associated gap is δ(A^S + 2B).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import savefig, stat_row, write_csv
from .loader import RunData


def mass_frame(run: RunData) -> pd.DataFrame:
    commits = run.commits.merge(
        run.steps[["prompt_id", "step", "base_state_risk", "w_rho"]],
        on=["prompt_id", "step"],
        how="left",
    )
    tau = run.temperature if run.temperature > 0 else 1.0
    logits = np.stack([np.asarray(v, dtype=float) for v in commits["cand_logits"]])
    dr = np.stack([np.asarray(v, dtype=float) for v in commits["cand_delta_r"]])
    lse = commits["logsumexp"].to_numpy()[:, None]

    q = np.exp(logits / tau - lse)  # unnormalized base mass per candidate
    mass = q.sum(axis=1)
    delta = np.clip(1.0 - mass, 0.0, 1.0)
    q_s = q / np.maximum(mass[:, None], 1e-300)

    a_s = (q_s * dr).sum(axis=1) - dr.min(axis=1)
    b_abs = np.abs(dr).max(axis=1)
    bound = (1.0 - delta) * a_s - 2.0 * b_abs * delta

    out = commits[
        ["prompt_id", "step", "abs_pos", "gate_active", "gate_reason", "m_t", "w_rho"]
    ].copy()
    out["shortlist_mass"] = mass
    out["delta"] = delta
    out["A_S"] = a_s
    out["B_abs"] = b_abs
    # Keep the legacy column name for artifact compatibility. Its value is a
    # sensitivity proxy unless the global off-shortlist bounded-risk assumption holds.
    out["gain_lower_bound"] = bound
    out["tightness_gap"] = a_s - bound  # = delta * (A_S + 2B)
    return out


def analyze(run: RunData, outdir: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = mass_frame(run)
    write_csv(frame, outdir, f"b3_mass_{run.name}")

    stats = pd.DataFrame(
        [
            stat_row("delta_mean", frame.groupby("prompt_id")["delta"].mean().to_numpy()),
            stat_row(
                "delta_p90",
                frame.groupby("prompt_id")["delta"].quantile(0.9).to_numpy(),
            ),
            stat_row("A_S_mean", frame.groupby("prompt_id")["A_S"].mean().to_numpy()),
            stat_row(
                "A_S_mean_active",
                frame[frame["gate_active"]].groupby("prompt_id")["A_S"].mean().to_numpy(),
            ),
            stat_row(
                "bound_mean_active",
                frame[frame["gate_active"]]
                .groupby("prompt_id")["gain_lower_bound"]
                .mean()
                .to_numpy(),
            ),
            stat_row(
                "tightness_gap_mean",
                frame.groupby("prompt_id")["tightness_gap"].mean().to_numpy(),
            ),
        ]
    )
    write_csv(stats, outdir, f"b3_summary_{run.name}")

    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
    axes[0].hist(frame["delta"], bins=80, density=True)
    axes[0].set_xlabel(r"$\delta$ (off-shortlist base mass)")
    axes[0].set_yscale("log")
    axes[1].hist(frame["A_S"], bins=80, density=True)
    axes[1].set_xlabel(r"$A^S$ (shortlist headroom)")
    axes[1].set_yscale("log")
    act = frame[frame["gate_active"]]
    axes[2].scatter(act["A_S"], act["gain_lower_bound"], s=2, alpha=0.15)
    lim = max(act["A_S"].max(), 1e-6) if len(act) else 1.0
    axes[2].plot([0, lim], [0, lim], "k:", lw=1)
    axes[2].set_xlabel(r"$A^S$")
    axes[2].set_ylabel(r"sensitivity $(1-\delta)A^S - 2B\delta$")
    for a in axes[:2]:
        a.set_ylabel("density")
    savefig(fig, outdir, f"b3_mass_{run.name}")

    return {"stats": stats, "n_commits": int(len(frame))}
