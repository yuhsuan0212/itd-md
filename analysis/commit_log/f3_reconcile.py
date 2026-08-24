"""Compare relative and absolute definitions of a shortlist risk trap.

The relative definition requires every candidate to raise risk
(``min ΔR > threshold``); the absolute definition requires every candidate's
resulting risk to remain positive.  This module reports prompt incidence and
trap counts under active-only/all-commit, strict/tie-inclusive, and measured
tolerance variants.  Logged risks include the configured margin, so an
unmargined variant cannot be reconstructed from these ledgers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import TIE_EPS, write_csv
from .loader import RunData


def variant_table(run: RunData) -> pd.DataFrame:
    commits = run.commits.merge(
        run.steps[["prompt_id", "step", "base_state_risk"]],
        on=["prompt_id", "step"],
        how="left",
    )
    dr = np.stack([np.asarray(v, dtype=float) for v in commits["cand_delta_r"]])
    base = commits["base_state_risk"].to_numpy()
    min_dr = dr.min(axis=1)
    min_abs = (base[:, None] + dr).min(axis=1)
    active = commits["gate_active"].to_numpy()
    n_prompts = run.prompts["prompt_id"].nunique()

    variants = {
        # (label, per-commit trap bool)
        "original: min dR > 0, active only": (min_dr > 0.0) & active,
        "original, all commits": min_dr > 0.0,
        "original, >= 0 (ties count), active": (min_dr >= 0.0) & active,
        "original with TIE_EPS (> 0.044), active": (min_dr > TIE_EPS) & active,
        "absolute: min (base+dR) > 0, active": (min_abs > 0.0) & active,
        "absolute, all commits": min_abs > 0.0,
        "absolute with TIE_EPS, active": (min_abs > TIE_EPS) & active,
        "absolute, >= 0 (trivially all), active": (min_abs >= 0.0) & active,
    }

    rows = []
    pid = commits["prompt_id"].to_numpy()
    for label, trap in variants.items():
        counts = pd.Series(trap.astype(int)).groupby(pid).sum()
        counts = counts.reindex(run.prompts["prompt_id"], fill_value=0)
        hit = counts > 0
        rows.append(
            {
                "variant": label,
                "frac_prompts_with_trap": float(hit.mean()),
                "mean_count_among_hit": float(counts[hit].mean()) if hit.any() else 0.0,
                "mean_count_all_prompts": float(counts.mean()),
                "n_prompts": int(n_prompts),
                "n_trap_commits": int(trap.sum()),
            }
        )
    return pd.DataFrame(rows)


def analyze(run: RunData, outdir: Path) -> pd.DataFrame:
    table = variant_table(run)
    write_csv(table, outdir, f"f3_allrisky_variants_{run.name}")
    return table
