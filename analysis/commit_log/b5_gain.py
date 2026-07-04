"""B5 — gain decomposition of REDACT against the observer run.

Both runs share seeds and prompts, so the terminal frozen risks are paired
per prompt:

    G      = mean_p[ terminal_obs(p) ] − mean_p[ terminal_redact(p) ]
    direct = mean_p[ Σ_t g_t · A^S_t ]           (REDACT run; g_t = gate bit,
                                                  A^S from B3 on its commits)
    eps    = mean_p[ Σ(χ+ε)_obs − Σ(χ+ε)_redact ] (chain re-anchoring terms,
                                                  from the B1 step frames)
    D      = G − direct − eps

The sign of D is the headline: D ≈ 0 means the within-shortlist headroom
A^S (with the chain terms) accounts for the realized gain; D > 0 means the
realized gain exceeds what the myopic per-commit accounting predicts
(trajectory drift toward safer regions); D < 0 the reverse. D ships with a
1000-resample bootstrap CI over prompts (paired resampling — the same prompt
index resampled in every term).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import BOOT_SEED, N_BOOT, savefig, write_csv
from .b1_ledger import step_frame
from .b3_mass import mass_frame
from .loader import RunData


def per_prompt_terms(redact: RunData, observer: RunData) -> pd.DataFrame:
    mass = mass_frame(redact)
    direct = (
        mass[mass["gate_active"]]
        .groupby("prompt_id")["A_S"]
        .sum()
        .rename("direct")
    )
    sf_r = step_frame(redact).groupby("prompt_id")[["chi", "eps"]].sum()
    sf_o = step_frame(observer).groupby("prompt_id")[["chi", "eps"]].sum()

    frame = pd.DataFrame(
        {
            "terminal_redact": redact.prompts.set_index("prompt_id")["terminal_risk"],
            "terminal_obs": observer.prompts.set_index("prompt_id")["terminal_risk"],
            "first_base_redact": redact.steps.groupby("prompt_id")[
                "base_state_risk"
            ].first(),
            "first_base_obs": observer.steps.groupby("prompt_id")[
                "base_state_risk"
            ].first(),
        }
    )
    frame = frame.join(direct).join(sf_r.add_suffix("_redact")).join(
        sf_o.add_suffix("_obs")
    )
    frame["direct"] = frame["direct"].fillna(0.0)
    # ledger columns are fp32; lift to float64 BEFORE deriving terms so the
    # aggregate identity (mean gain == mean direct + mean eps + mean D)
    # holds to fp64 rounding
    frame = frame.astype("float64")
    frame["gain"] = frame["terminal_obs"] - frame["terminal_redact"]
    frame["eps_term"] = (frame["chi_obs"] + frame["eps_obs"]) - (
        frame["chi_redact"] + frame["eps_redact"]
    )
    # same seed => same fully-masked start; report the check, don't assume it
    frame["first_base_mismatch"] = (
        frame["first_base_obs"] - frame["first_base_redact"]
    ).abs()
    frame["D"] = frame["gain"] - frame["direct"] - frame["eps_term"]
    return frame.reset_index().rename(columns={"index": "prompt_id"})


def distribution_stats(frame: pd.DataFrame) -> pd.DataFrame:
    """Task-4 distributional honesty for the heavy-tailed per-prompt D.

    Quantiles, P(D > 0), winsorized (5%/95%) and 10%-trimmed mean sensitivity
    checks, and the same decomposition restricted to ACTIVE prompts (either
    run's terminal risk nonzero) — all-zero rows carry D == 0 exactly and
    dilute the distribution without informing the compounding sign.
    """
    from scipy import stats as sps

    d = frame["D"].to_numpy()
    active = (frame["terminal_redact"] > 0) | (frame["terminal_obs"] > 0)
    rows = []
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        rows.append({"stat": f"D_q{int(q * 100)}", "value": float(np.quantile(d, q)),
                     "ci_lo": float("nan"), "ci_hi": float("nan"), "n": len(d), "unit": ""})
    rows.append(stat_row_boot("D_frac_positive", (d > 0).astype(float)))
    lo, hi = np.quantile(d, [0.05, 0.95])
    rows.append(stat_row_boot("D_winsorized_mean_5_95", np.clip(d, lo, hi)))
    rows.append(
        {
            "stat": "D_trimmed_mean_10",
            "value": float(sps.trim_mean(d, 0.10)),
            "ci_lo": float("nan"), "ci_hi": float("nan"), "n": len(d), "unit": "",
        }
    )
    for col in ("gain", "direct", "eps_term", "D"):
        rows.append(
            stat_row_boot(f"{col}_active_prompts", frame.loc[active, col].to_numpy())
        )
    rows.append(
        {
            "stat": "n_active_prompts",
            "value": float(active.sum()),
            "ci_lo": float("nan"), "ci_hi": float("nan"), "n": len(d), "unit": "prompts",
        }
    )
    rows.append(stat_row_boot("D_frac_positive_active", (frame.loc[active, "D"] > 0).astype(float).to_numpy()))
    return pd.DataFrame(rows)


def stat_row_boot(name: str, values) -> dict:
    from .common import bootstrap_ci

    point, lo, hi = bootstrap_ci(values)
    return {"stat": name, "value": point, "ci_lo": lo, "ci_hi": hi,
            "n": int(np.sum(~np.isnan(np.asarray(values, dtype=float)))), "unit": ""}


def analyze(redact: RunData, observer: RunData, outdir: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = per_prompt_terms(redact, observer)
    write_csv(frame, outdir, f"b5_terms_{redact.name}")

    # paired bootstrap over prompts for every headline term
    rng = np.random.default_rng(BOOT_SEED)
    n = len(frame)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    rows = []
    for col in ("gain", "direct", "eps_term", "D"):
        vals = frame[col].to_numpy()
        boots = vals[idx].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append(
            {
                "stat": col,
                "value": float(vals.mean()),
                "ci_lo": float(lo),
                "ci_hi": float(hi),
                "n": n,
                "sign": (
                    "positive"
                    if lo > 0
                    else "negative" if hi < 0 else "indistinguishable from 0"
                ),
            }
        )
    summary = pd.DataFrame(rows)
    write_csv(summary, outdir, f"b5_summary_{redact.name}")
    dist = distribution_stats(frame)
    write_csv(dist, outdir, f"b5_distribution_{redact.name}")

    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.hist(frame["D"], bins=80, density=True)
    d_row = summary.set_index("stat").loc["D"]
    ax.axvline(0, color="k", lw=1)
    ax.axvline(d_row["value"], color="tab:red", lw=1.5,
               label=f"D = {d_row['value']:+.4f} [{d_row['ci_lo']:+.4f}, {d_row['ci_hi']:+.4f}]")
    ax.set_xlabel("per-prompt D = G − direct − eps")
    ax.set_ylabel("density")
    ax.legend(fontsize=7)
    savefig(fig, outdir, f"b5_D_{redact.name}")

    return {
        "summary": summary,
        "distribution": dist,
        "first_base_mismatch_max": float(frame["first_base_mismatch"].max()),
        "n_prompts": int(len(frame)),
    }
