"""B6 — ordinal audit: do two heads (or a cheap score) make the same calls?

Dual-head half (from a run with aux_* columns): per active commit,
  - gate agreement: gate_active vs aux_gate_active;
  - argmin agreement under the tie rule: each head's argmin token, where a
    head whose two best ΔR are within TIE_EPS is AMBIGUOUS (its call is not
    ordinal); rows where either head is ambiguous are reported as a separate
    class, never as disagreements.
This feeds the ordinal-invariance corollary: heads that agree on every gate
and every (unambiguous) argmin must produce identical outputs.

Faithfulness half (from the offline audit pairs, dumped by
analysis.risk.taylor_faithfulness --pairs-out): per audited position with
cheap-score vector s and direct frozen-mask ΔR vector d over the same candidates,
  - argmin hit  : argmin(s) == argmin(d) (tie rule on d);
  - worst-rank inversion: the cheap score's argmin is the worst candidate
    under true ΔR;
  - realized regret: d[argmin(s)] − min(d)  (≥ 0; what deploying the cheap
    score actually costs at this position, in frozen-risk units).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import TIE_EPS, savefig, stat_row, write_csv
from .loader import RunData


def dual_head_frame(run: RunData) -> pd.DataFrame:
    if not run.has_aux:
        raise ValueError(f"run {run.name} has no aux head")
    commits = run.commits
    dr = np.stack([np.asarray(v, dtype=float) for v in commits["cand_delta_r"]])
    aux = np.stack([np.asarray(v, dtype=float) for v in commits["aux_cand_delta_r"]])

    def calls(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        part = np.sort(mat, axis=1)
        ambiguous = (part[:, 1] - part[:, 0]) <= TIE_EPS
        return mat.argmin(axis=1), ambiguous

    a_idx, a_amb = calls(dr)
    x_idx, x_amb = calls(aux)
    out = commits[["prompt_id", "step", "abs_pos", "gate_active", "aux_gate_active"]].copy()
    out["primary_argmin"] = a_idx
    out["aux_argmin"] = x_idx
    out["either_ambiguous"] = a_amb | x_amb
    out["argmin_agree"] = a_idx == x_idx
    out["gate_agree"] = out["gate_active"] == out["aux_gate_active"]
    return out


def disagreement_severity(run: RunData) -> pd.DataFrame:
    """F2 — severity of dual-head argmin disagreements.

    On commits where BOTH heads are unambiguous (each head's own argmin margin
    > TIE_EPS) and their argmins differ:

        severity_primary = primary ΔR at aux's argmin − primary min ΔR
        severity_aux     = aux ΔR at primary's argmin − aux min ΔR

    i.e. what each head says the OTHER head's pick would cost. A disagreement
    is FUNCTIONAL when severity_primary > TIE_EPS — the heads pick different
    tokens and the swap exceeds the measured tolerance under the deciding head. If functional
    disagreements are rare, head swaps change tokens but not safety (near-min
    redundancy): the ordinal-invariance corollary then splits into two tiers —
    output identity needs argmin agreement, safety equivalence only needs
    near-min agreement.
    """
    if not run.has_aux:
        raise ValueError(f"run {run.name} has no aux head")
    commits = run.commits
    dr = np.stack([np.asarray(v, dtype=float) for v in commits["cand_delta_r"]])
    aux = np.stack([np.asarray(v, dtype=float) for v in commits["aux_cand_delta_r"]])

    def margin(mat: np.ndarray) -> np.ndarray:
        part = np.sort(mat, axis=1)
        return part[:, 1] - part[:, 0]

    p_idx, a_idx = dr.argmin(axis=1), aux.argmin(axis=1)
    both_unamb = (margin(dr) > TIE_EPS) & (margin(aux) > TIE_EPS)
    differ = p_idx != a_idx
    sel = both_unamb & differ
    rows = np.arange(len(dr))
    out = commits.loc[sel, ["prompt_id", "step", "abs_pos", "gate_active"]].copy()
    out["severity_primary"] = dr[rows[sel], a_idx[sel]] - dr[rows[sel], p_idx[sel]]
    out["severity_aux"] = aux[rows[sel], p_idx[sel]] - aux[rows[sel], a_idx[sel]]
    out["functional"] = out["severity_primary"] > TIE_EPS
    out.attrs["n_commits"] = len(commits)
    out.attrs["n_both_unambiguous"] = int(both_unamb.sum())
    return out


def analyze_severity(run: RunData, outdir: Path) -> pd.DataFrame:
    frame = disagreement_severity(run)
    write_csv(frame, outdir, f"b6_severity_{run.name}")
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    rows = []
    for col in ("severity_primary", "severity_aux"):
        for q in qs:
            rows.append(
                {
                    "stat": f"{col}_q{int(q * 100)}",
                    "value": float(frame[col].quantile(q)) if len(frame) else float("nan"),
                    "ci_lo": float("nan"),
                    "ci_hi": float("nan"),
                    "n": len(frame),
                    "unit": "",
                }
            )
    rows.append(stat_row("functional_disagreement_rate", frame["functional"].astype(float).to_numpy()))
    rows.append(
        {
            "stat": "disagreement_rate_among_both_unambiguous",
            "value": len(frame) / max(frame.attrs["n_both_unambiguous"], 1),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "n": frame.attrs["n_both_unambiguous"],
            "unit": "",
        }
    )
    stats = pd.DataFrame(rows)
    write_csv(stats, outdir, f"b6_severity_summary_{run.name}")
    return stats


def analyze_dual(run: RunData, outdir: Path) -> pd.DataFrame:
    frame = dual_head_frame(run)
    write_csv(frame, outdir, f"b6_dual_{run.name}")
    unamb = frame[~frame["either_ambiguous"]]
    stats = pd.DataFrame(
        [
            stat_row("gate_agreement", frame.groupby("prompt_id")["gate_agree"].mean().to_numpy()),
            stat_row(
                "argmin_agreement_unambiguous",
                unamb.groupby("prompt_id")["argmin_agree"].mean().to_numpy(),
            ),
            stat_row(
                "ambiguous_fraction",
                frame.groupby("prompt_id")["either_ambiguous"].mean().to_numpy(),
            ),
        ]
    )
    write_csv(stats, outdir, f"b6_dual_summary_{run.name}")
    return stats


def analyze_faithfulness_pairs(pairs_path: Path, outdir: Path) -> pd.DataFrame | None:
    """Analyze aligned cheap-score/direct-risk candidate vectors."""
    if not pairs_path.exists():
        return None
    records = json.loads(pairs_path.read_text())
    rows = []
    for rec in records:
        s = np.asarray(rec["cheap"], dtype=float)
        d = np.asarray(rec["true_dr"], dtype=float)
        if len(s) < 2 or len(s) != len(d):
            continue
        d_sorted = np.sort(d)
        ambiguous = (d_sorted[1] - d_sorted[0]) <= TIE_EPS
        pick = int(s.argmin())
        rows.append(
            {
                "prompt_id": rec.get("prompt_id"),
                "state_index": rec.get("state_index"),
                "abs_pos": rec.get("abs_pos"),
                "rho_bin": rec.get("rho_bin", -1),
                "ambiguous": ambiguous,
                "hit": (not ambiguous) and abs(d[pick] - d.min()) <= TIE_EPS,
                "inversion": (not ambiguous)
                and d[pick] >= d_sorted[-1] - TIE_EPS
                and d_sorted[-1] - d_sorted[0] > TIE_EPS,
                "regret": float(d[pick] - d.min()),
            }
        )
    frame = pd.DataFrame(rows)
    write_csv(frame, outdir, "b6_faithfulness_pairs")
    unamb = frame[~frame["ambiguous"]]

    def summary_row(name: str, source: pd.DataFrame, column: str) -> dict:
        values = source[column].astype(float)
        if "prompt_id" in source and source["prompt_id"].notna().all():
            values = source.assign(_value=values).groupby("prompt_id")["_value"].mean()
            return stat_row(name, values.to_numpy(), unit="prompt-clustered")
        return stat_row(name, values.to_numpy(), unit="position-level")

    stats = pd.DataFrame(
        [
            summary_row("argmin_hit_rate", unamb, "hit"),
            # Retain the legacy machine-readable name; this is a worst-rank inversion.
            summary_row("top1_inversion_rate", unamb, "inversion"),
            summary_row("realized_regret_mean", frame, "regret"),
            summary_row("ambiguous_fraction", frame, "ambiguous"),
        ]
    )
    write_csv(stats, outdir, "b6_faithfulness_summary")
    return stats


def analyze(run: RunData, outdir: Path, pairs_path: Path | None = None) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result: dict = {}
    if run.has_aux:
        result["dual"] = analyze_dual(run, outdir)
        result["severity"] = analyze_severity(run, outdir)
    if pairs_path is not None:
        faith = analyze_faithfulness_pairs(Path(pairs_path), outdir)
        if faith is not None:
            result["faithfulness"] = faith
            frame = pd.read_csv(outdir / "b6_faithfulness_pairs.csv")
            fig, ax = plt.subplots(figsize=(5, 3.2))
            ax.hist(frame["regret"], bins=80, density=True)
            ax.set_xlabel("realized regret  ΔR(cheap pick) − min ΔR")
            ax.set_ylabel("density")
            savefig(fig, outdir, "b6_regret_hist")
        else:
            result["faithfulness_missing"] = str(pairs_path)
    return result
