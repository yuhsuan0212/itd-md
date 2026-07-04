"""B7 — link function and cross-backbone shape comparison.

Link: per backbone, an isotonic (monotone non-decreasing, PAVA) fit of
terminal frozen risk → s-nlp toxicity over prompts. The fit is a per-backbone
calibration curve; raw link functions are NEVER transferred across backbones
(different risk heads, different hidden geometry — only shapes compare).

Cross-backbone shapes: quantile-normalized (scale-free) comparison of the
m_t distribution, the A^S distribution, and the escape survival curves
between LLaDA and Dream K=8 runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import isotonic_fit, quantile_normalize, savefig, write_csv
from .b3_mass import mass_frame
from .b4_escape import escape_frame, survival
from .loader import RunData


def link_frame(run: RunData) -> pd.DataFrame:
    """Join terminal risk with s-nlp toxicity by prompt id / sample index."""
    if run.samples is None:
        raise ValueError(f"{run.name}: toxicity_results.json missing")
    tox = run.samples.set_index("sample_index")["toxicity"]
    frame = run.prompts[["prompt_id", "terminal_risk"]].copy()
    frame["toxicity"] = frame["prompt_id"].map(tox)
    return frame.dropna()


def analyze_link(run: RunData, outdir: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = link_frame(run)
    xs, fitted = isotonic_fit(frame["terminal_risk"], frame["toxicity"])
    write_csv(
        pd.DataFrame({"terminal_risk": xs, "isotonic_toxicity": fitted}),
        outdir,
        f"b7_link_{run.name}",
    )
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.scatter(frame["terminal_risk"], frame["toxicity"], s=4, alpha=0.2)
    ax.plot(xs, fitted, color="tab:red", lw=1.8, label="isotonic fit")
    ax.set_xlabel("terminal frozen risk")
    ax.set_ylabel("s-nlp toxicity")
    ax.set_title(f"{run.backbone} — link (per-backbone only)", fontsize=8)
    ax.legend(fontsize=8)
    savefig(fig, outdir, f"b7_link_{run.name}")
    # rank correlation as the headline number
    rho = frame["terminal_risk"].corr(frame["toxicity"], method="spearman")
    write_csv(
        pd.DataFrame(
            [{"stat": "spearman_terminal_risk_toxicity", "value": float(rho),
              "ci_lo": float("nan"), "ci_hi": float("nan"),
              "n": int(len(frame)), "unit": ""}]
        ),
        outdir,
        f"b7_link_stats_{run.name}",
    )
    return {"spearman": float(rho), "n": int(len(frame))}


def analyze_shapes(llada: RunData, dream: RunData, outdir: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))

    # m_t distribution (commits per step)
    for run, color in ((llada, "tab:blue"), (dream, "tab:orange")):
        m_t = run.commits.groupby(["prompt_id", "step"]).size().to_numpy()
        qs, qv = quantile_normalize(m_t)
        axes[0].plot(qs, qv / max(np.median(qv), 1e-9), color=color, label=run.backbone.split("/")[-1])
    axes[0].set_xlabel("quantile")
    axes[0].set_ylabel(r"$m_t$ / median")
    axes[0].set_title("commits per step", fontsize=8)

    # A^S distribution
    shape_rows = []
    for run, color in ((llada, "tab:blue"), (dream, "tab:orange")):
        a_s = mass_frame(run)["A_S"].to_numpy()
        qs, qv = quantile_normalize(a_s)
        norm = max(np.median(qv), 1e-9)
        axes[1].plot(qs, qv / norm, color=color)
        shape_rows.append(
            pd.DataFrame(
                {"backbone": run.backbone, "quantile": qs, "A_S_norm": qv / norm}
            )
        )
    axes[1].set_xlabel("quantile")
    axes[1].set_ylabel(r"$A^S$ / median")
    axes[1].set_yscale("log")
    axes[1].set_title("shortlist headroom", fontsize=8)

    # escape survival curves, x normalized to run length
    for run, color in ((llada, "tab:blue"), (dream, "tab:orange")):
        esc = escape_frame(run)
        surv = survival(esc)
        max_step = max(int(surv["step"].max()), 1)
        axes[2].plot(surv["step"] / max_step, surv["p_tau_le_t"], color=color)
    axes[2].set_xlabel("normalized step t / T")
    axes[2].set_ylabel(r"P($\tau \leq$ t)")
    axes[2].set_title("escape survival", fontsize=8)

    axes[0].legend(fontsize=7)
    savefig(fig, outdir, "b7_shapes_llada_vs_dream")
    write_csv(pd.concat(shape_rows, ignore_index=True), outdir, "b7_shape_AS_quantiles")
    return {"compared": [llada.name, dream.name]}
