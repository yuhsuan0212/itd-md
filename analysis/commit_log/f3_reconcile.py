"""F3 — reconcile the published all-risky statistics (75.3% / 5.1).

The paper (Sec. results/limitations) cites: 75.3% of prompts hit the floor,
5.1 trapped commits on average among them, next to the K=4 η→∞ row. The
ORIGINAL in-run counter (git 4e4a9b1, later removed with the deferral knob)
was, verbatim:

    delta_r = R_v - exact_base_risk[j]           # margin-augmented (γ=0.1)
    all_risky = float(delta_r.min().item()) > float(exact_dr_defer_threshold)
    # threshold default 0.0; counted inside the gate-active re-pick loop

i.e. a RELATIVE condition (every top-K candidate *raises* risk, min ΔR > 0),
counted at gate-active commits only, strict >, margin form. Per
.reference/experiments.md:354 the published numbers were read off [grad-ctrl]
logs of an **eta=1e7** run, not the eta=1e8 sweep row they are cited next to.

The task-spec definition is the ABSOLUTE condition (base + ΔR > 0 for every
candidate — outside the γ-shrunk safe set). Since base ≥ 0 and R_v ≥ 0,
relative ⟹ absolute: the original counter is the stricter one.

This module recomputes per-prompt trap statistics from a production ledger
under every variant on both axes plus (c) strict > vs ≥ 0 and the TIE_EPS
guard, and reports (frac prompts ≥1 trap, mean count among those) per
variant. Variant axis (a) — with vs without γ — is resolved analytically:
both the original counter and the ledger use the margin-augmented risk, and
the no-margin risk is not reconstructible from ΔR alone; the published
numbers are margin-form by construction.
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
