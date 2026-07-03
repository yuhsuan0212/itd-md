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
        "first_base_mismatch_max": float(frame["first_base_mismatch"].max()),
        "n_prompts": int(len(frame)),
    }
