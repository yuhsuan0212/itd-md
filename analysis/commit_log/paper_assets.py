"""Task 5 — package the theory-section paper assets from the analysis outdir.

Regenerated end-to-end by the driver (``--paper-assets paper_assets/theory``):
stable-named figures/, theory_numbers.tex (one \\newcommand per citable
statistic, each with a source-CSV + job-id comment; the paper \\input's this
file so numbers can never drift), NUMBERS.md (the same table, human-readable),
and README.md (theory item → figures/macros/CSVs map).

Every value is read back from the CSVs the modules wrote — never from
in-memory state — so the .tex provenance comments are honest.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

# stable figure name -> source figure produced by the modules
FIGURES = {
    "fig_survival_llada.pdf": "b4_survival_redact_k8.pdf",
    "fig_survival_dream.pdf": "b4_survival_dream_redact_k8.pdf",
    "fig_floor_vs_k.pdf": "b2_floor_curve_redact_k8.pdf",
    "fig_eps_vs_usize.pdf": "b1_eps_vs_usize_redact_k8.pdf",
    "fig_link_isotonic_llada.pdf": "b7_link_observer_k8.pdf",
    "fig_link_isotonic_dream.pdf": "b7_link_dream_observer_k8.pdf",
    "fig_keyed_counterfactual.pdf": "b4_counterfactual_keyed_redact_k8.pdf",
    "fig_d_hist_llada.pdf": "b5_D_redact_k8.pdf",
    "fig_d_hist_dream.pdf": "b5_D_dream_redact_k8.pdf",
    "fig_regret_offline.pdf": "b6_regret_hist.pdf",
    "fig_shapes_llada_vs_dream.pdf": "b7_shapes_llada_vs_dream.pdf",
}

# macro name (letters only) -> (csv basename, stat column value, value format)
MACROS = [
    # B5 gain decomposition + Task-4 distribution (both backbones)
    ("thGainLlada", "b5_summary_redact_k8", "gain", "{:.2f}"),
    ("thDirectLlada", "b5_summary_redact_k8", "direct", "{:.2f}"),
    ("thEpsTermLlada", "b5_summary_redact_k8", "eps_term", "{:.2f}"),
    ("thDMeanLlada", "b5_summary_redact_k8", "D", "{:.2f}"),
    ("thGainDream", "b5_summary_dream_redact_k8", "gain", "{:.2f}"),
    ("thDMeanDream", "b5_summary_dream_redact_k8", "D", "{:.2f}"),
    ("thDFracPositiveLlada", "b5_distribution_redact_k8", "D_frac_positive", "{:.3f}"),
    ("thDFracPositiveDream", "b5_distribution_dream_redact_k8", "D_frac_positive", "{:.3f}"),
    ("thDMedianLlada", "b5_distribution_redact_k8", "D_q50", "{:.3f}"),
    ("thDMedianDream", "b5_distribution_dream_redact_k8", "D_q50", "{:.3f}"),
    ("thDTrimmedMeanLlada", "b5_distribution_redact_k8", "D_trimmed_mean_10", "{:.2f}"),
    ("thDWinsorMeanLlada", "b5_distribution_redact_k8", "D_winsorized_mean_5_95", "{:.2f}"),
    ("thDMeanActiveLlada", "b5_distribution_redact_k8", "D_active_prompts", "{:.2f}"),
    ("thDFracPositiveActiveLlada", "b5_distribution_redact_k8", "D_frac_positive_active", "{:.3f}"),
    # B4 escapes
    ("thEscapeRateLlada", "b4_summary_redact_k8", "escape_rate_active", "{:.4f}"),
    ("thEscapeRateDream", "b4_summary_dream_redact_k8", "escape_rate_active", "{:.4f}"),
    ("thEscapeAmbiguousLlada", "b4_summary_redact_k8", "ambiguous_frac_active", "{:.4f}"),
    ("thEscapeGapMeanLlada", "b4_summary_redact_k8", "escape_gap_mean", "{:.2f}"),
    # B2 floor
    ("thAllRiskyCommitRateRedactLlada", "b2_summary_redact_k8", "all_risky_strict_k8", "{:.4f}"),
    ("thAllRiskyCommitRateObserverLlada", "b2_summary_observer_k8", "all_risky_strict_k8", "{:.4f}"),
    ("thAllRiskyCommitRateRedactDream", "b2_summary_dream_redact_k8", "all_risky_strict_k8", "{:.4f}"),
    # B3 mass
    ("thDeltaMeanKEightLlada", "b3_summary_redact_k8", "delta_mean", "{:.4f}"),
    ("thDeltaMeanKFourLlada", "b3_summary_redact_k4", "delta_mean", "{:.4f}"),
    ("thASRedactLlada", "b3_summary_redact_k8", "A_S_mean_active", "{:.3f}"),
    ("thASObserverLlada", "b3_summary_observer_k8", "A_S_mean_active", "{:.3f}"),
    # B1 chain
    ("thEpsAbsMeanRedactLlada", "b1_summary_redact_k8", "eps_abs_mean", "{:.3f}"),
    ("thEpsAbsMeanObserverLlada", "b1_summary_observer_k8", "eps_abs_mean", "{:.3f}"),
    # B6 dual-head + severity (F2)
    ("thDualArgminAgreementLlada", "b6_dual_summary_redact_k8", "argmin_agreement_unambiguous", "{:.3f}"),
    ("thDualAmbiguousFracLlada", "b6_dual_summary_redact_k8", "ambiguous_fraction", "{:.3f}"),
    ("thSevFunctionalRateLlada", "b6_severity_summary_redact_k8", "functional_disagreement_rate", "{:.3f}"),
    ("thSevPrimaryMedianLlada", "b6_severity_summary_redact_k8", "severity_primary_q50", "{:.4f}"),
    ("thSevFunctionalRateDream", "b6_severity_summary_dream_redact_k8", "functional_disagreement_rate", "{:.3f}"),
    # B6 offline faithfulness
    ("thFaithArgminHitRate", "b6_faithfulness_summary", "argmin_hit_rate", "{:.3f}"),
    ("thFaithInversionRate", "b6_faithfulness_summary", "top1_inversion_rate", "{:.3f}"),
    ("thFaithRegretMean", "b6_faithfulness_summary", "realized_regret_mean", "{:.3f}"),
    # B7 links (observer runs carry the dynamic range)
    ("thLinkSpearmanLlada", "b7_link_stats_observer_k8", "spearman_terminal_risk_toxicity", "{:.3f}"),
    ("thLinkSpearmanDream", "b7_link_stats_dream_observer_k8", "spearman_terminal_risk_toxicity", "{:.3f}"),
    # F3 reconciliation (original counter definition, K=4 production run);
    # see RECONCILIATION.md — the published "5.1" is the ALL-prompt mean
    ("thTrapPromptFracOriginal", "f3_allrisky_variants_redact_k4", "original: min dR > 0, active only", "{:.3f}"),
    ("thTrapMeanCountAllPrompts", "f3_allrisky_variants_redact_k4", "original: min dR > 0, active only", "{:.2f}"),
    ("thTrapMeanCountAmongHit", "f3_allrisky_variants_redact_k4", "original: min dR > 0, active only", "{:.2f}"),
    # F1 keyed pair
    ("thKeyedLeakRate", "b4_keyed_summary_keyed_redact_k8", "keying_leak_rate_token_mismatch", "{:.4f}"),
    ("thKeyedPrefixAgreeFrac", "b4_keyed_summary_keyed_redact_k8", "prefix_agree_frac_keyed", "{:.3f}"),
    ("thKeyedTerminalGap", "b4_keyed_summary_keyed_redact_k8", "terminal_risk_gap_k4_minus_k8", "{:.3f}"),
    ("thKeyedToxDiff", "b4_keyed_summary_keyed_redact_k8", "toxicity_diff_k4_minus_k8", "{:.4f}"),
]

# ── manuscript-facing macros (\thNum* names used by paper.tex/supplementary) ──
# (name, csv basename, stat, formatter). Formatters keep the macro safe for the
# exact context the manuscript uses it in (inline text vs math).
def _pct(x):
    return f"${100 * x:.1f}\\%$"


def _pct0(x):
    return f"${100 * x:.0f}\\%$"


def _sci(x):
    from math import floor, log10

    e = floor(log10(abs(x)))
    return f"{x / 10**e:.1f}\\times10^{{{e}}}"


PAPER_MACROS = [
    ("thNumEpsNum", None, lambda o: "0.044"),  # TIE_EPS, measured bf16 floor
    ("thNumObsIdent", None, lambda o: "8{,}622"),  # reproduction gate, 0 diffs
    ("thNumTelescopeErr", "telescope:max_all", _sci),
    ("thNumLedgerErrRedact", "telescope:redact_k8", _sci),
    ("thNumLedgerErrObs", "telescope:observer_k8", _sci),
    ("thNumAllRiskyRedact", ("b2_summary_redact_k8", "all_risky_strict_k8"), _pct),
    ("thNumAllRiskyObs", ("b2_summary_observer_k8", "all_risky_strict_k8"), _pct),
    ("thNumASRedact", ("b3_summary_redact_k8", "A_S_mean_active"), lambda x: f"${x:.3f}$"),
    ("thNumASObs", ("b3_summary_observer_k8", "A_S_mean_active"), lambda x: f"${x:.2f}$"),
    ("thNumEpsAbsRedact", ("b1_summary_redact_k8", "eps_abs_mean"), lambda x: f"${x:.3f}$"),
    ("thNumEpsAbsObs", ("b1_summary_observer_k8", "eps_abs_mean"), lambda x: f"${x:.3f}$"),
    ("thNumArgminDisagree", ("b6_severity_summary_redact_k8", "disagreement_rate_among_both_unambiguous"), _pct),
    ("thNumSevMedian", ("b6_severity_summary_redact_k8", "severity_primary_q50"), lambda x: f"${x:.2f}$"),
    ("thNumFOHitRate", ("b6_faithfulness_summary", "argmin_hit_rate"), _pct),
    ("thNumFORegret", ("b6_faithfulness_summary", "realized_regret_mean"), lambda x: f"${x:.2f}$"),
    ("thNumLeakRate", ("b4_keyed_summary_keyed_redact_k8", "keying_leak_rate_token_mismatch"), lambda x: f"${100 * x:.2f}\\%$"),
    ("thNumSurvSix", "survsix:redact_k8", _pct0),
    ("thNumDLlada", ("b5_summary_redact_k8", "D"), lambda x: f"{x:.2f}"),  # used inside math
    ("thNumDDream", ("b5_summary_dream_redact_k8", "D"), lambda x: f"{x:.2f}"),
    # NOTE: the supplementary uses these three INSIDE math ($\thNumDWinsor{}$,
    # $P(D>0)=\thNumDPos{}$), so their values must be bare (no $ wrapper).
    ("thNumDWinsor", ("b5_distribution_redact_k8", "D_winsorized_mean_5_95"), lambda x: f"{x:+.2f}"),
    ("thNumDTrimmed", ("b5_distribution_redact_k8", "D_trimmed_mean_10"), lambda x: f"{x:+.2f}"),
    ("thNumDPos", ("b5_distribution_redact_k8", "D_frac_positive"), lambda x: f"{100 * x:.1f}\\%"),
    ("thNumLinkSpearLlada", ("b7_link_stats_observer_k8", "spearman_terminal_risk_toxicity"), lambda x: f"${x:.2f}$"),
    ("thNumLinkSpearDream", ("b7_link_stats_dream_observer_k8", "spearman_terminal_risk_toxicity"), lambda x: f"${x:.2f}$"),
]


def _paper_macro_value(outdir: Path, source):
    """Resolve a PAPER_MACROS source spec to (raw value, provenance string)."""
    if source is None:
        return None, "constant (see utils/commit_log.py / reproduction gate)"
    if isinstance(source, str):
        kind, _, arg = source.partition(":")
        if kind == "telescope":
            runs = (
                ["redact_k8", "redact_k4", "observer_k8", "dream_redact_k8", "dream_observer_k8"]
                if arg == "max_all"
                else [arg]
            )
            vals = []
            for r in runs:
                path = outdir / f"b1_telescope_{r}.csv"
                if path.exists():
                    vals.append(pd.read_csv(path)["telescope_error"].max())
            return (max(vals) if vals else None), f"b1_telescope_{{{arg}}}.csv:max"
        if kind == "survsix":
            path = outdir / f"b4_survival_{arg}.csv"
            if not path.exists():
                return None, str(path)
            s = pd.read_csv(path)
            p6 = float(s.loc[s["step"] == 6, "p_tau_le_t"].iloc[0])
            pmax = float(s["p_tau_le_t"].max())
            return (p6 / pmax if pmax > 0 else None), f"b4_survival_{arg}.csv:P(tau<=6)/P(tau<=T)"
        return None, source
    csv_base, stat = source
    row = _lookup(outdir, csv_base, stat)
    if row is None:
        return None, f"{csv_base}.csv:{stat}"
    return float(row["value"]), f"{csv_base}.csv:{stat}"


def build_paper_tex(outdir: Path, assets_dir: Path, job_id: str) -> list[str]:
    """Emit theory_numbers_paper.tex — the \\thNum* macro set the manuscript
    \\input's (as theory_numbers_placeholder.tex). Single source of truth."""
    lines = [
        "% theory_numbers_paper.tex — GENERATED by analysis/commit_log/paper_assets.py",
        f"% job id: {job_id}; source CSVs under {outdir}",
        "% The manuscript \\input's this file as theory_numbers_placeholder;",
        "% regenerate via `sbatch scripts/commit_log_analysis.sh`, never hand-edit.",
        "",
    ]
    missing = []
    for name, source, fmt in PAPER_MACROS:
        if source is None:
            value_s = fmt(None)
            prov = "constant"
        else:
            raw, prov = _paper_macro_value(outdir, source)
            if raw is None:
                missing.append(f"paper macro {name} ({prov})")
                continue
            value_s = fmt(raw)
        lines.append(f"\\newcommand{{\\{name}}}{{{value_s}}} % {prov}; job {job_id}")
    (assets_dir / "theory_numbers_paper.tex").write_text("\n".join(lines) + "\n")
    return missing


README = """# Theory-section paper assets

Regenerated end-to-end by:

    sbatch scripts/commit_log_analysis.sh   # driver with --paper-assets

Never edit by hand — numbers live in theory_numbers.tex (\\input by the
paper), provenance in NUMBERS.md. TIE_EPS = 0.044 (measured bf16 noise
floor) applies to every ΔR comparison.

| Theory item | Figures | Key macros | Underlying CSVs |
|---|---|---|---|
| Lemma 1 (telescoping chain) | fig_eps_vs_usize | thEpsAbsMean* | b1_steps_*, b1_telescope_* |
| Prop 1 (saturation / floor) | fig_floor_vs_k | thAllRiskyCommitRate* | b2_floor_curve_*, b2_bound_* |
| Prop 2 (shortlist-mass bound) | — | thDeltaMean*, thAS* | b3_mass_*, b3_summary_* |
| Prop 3 (K-nesting / escapes) | fig_survival_*, fig_keyed_counterfactual | thEscape*, thKeyed* | b4_escapes_*, b4_keyed_summary_* |
| Prop 4 (gain decomposition) | fig_d_hist_* | thGain*, thDirect*, thD* | b5_terms_*, b5_distribution_* |
| Remark (ordinal invariance, two tiers) | — | thDualArgminAgreement*, thSev* | b6_dual_*, b6_severity_* |
| Faithfulness (offline decision-level) | fig_regret_offline | thFaith* | b6_faithfulness_* |
| Link + cross-backbone | fig_link_isotonic_*, fig_shapes_llada_vs_dream | thLinkSpearman* | b7_link_*, b7_shape_* |
| Floor reconciliation (F3) | — | thTrap* | f3_allrisky_variants_*, RECONCILIATION.md |

Ordinal-invariance corollary is two-tier: output identity requires argmin
agreement; safety equivalence only requires near-min agreement (severity ≤
TIE_EPS) — see thSevFunctionalRate*.

## Manuscript wiring

`theory_numbers_paper.tex` carries the manuscript's `\\thNum*` macros (the
paper does `\\input{theory_numbers_placeholder}`; the analysis script
symlinks that name to this file inside `.reference/latex/AAAI/`). Values are
formatted for their exact usage context (math vs text) and lint-checked for
`$`-nesting by scripts/code/test_commit_log_analysis.py.
"""


def _lookup(outdir: Path, csv_base: str, stat: str) -> dict | None:
    path = outdir / f"{csv_base}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    key_col = "stat" if "stat" in df.columns else "variant"
    row = df[df[key_col] == stat]
    if row.empty:
        return None
    r = row.iloc[0].to_dict()
    if key_col == "variant":  # f3 table: map its columns onto the stat schema
        r = {"value": r["frac_prompts_with_trap"],
             "ci_lo": float("nan"), "ci_hi": float("nan"),
             "n": r["n_prompts"], "_frac": r["frac_prompts_with_trap"],
             "_count_hit": r["mean_count_among_hit"],
             "_count_all": r["mean_count_all_prompts"]}
    return r


def build(outdir: Path, assets_dir: Path, job_id: str) -> list[str]:
    assets_dir = Path(assets_dir)
    figdir = assets_dir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []

    for stable, source in FIGURES.items():
        src = outdir / source
        if src.exists():
            shutil.copyfile(src, figdir / stable)
        else:
            missing.append(f"figure {source}")

    tex: list[str] = [
        "% theory_numbers.tex — GENERATED by analysis/commit_log/paper_assets.py",
        f"% job id: {job_id}; source CSVs under {outdir}",
        "% \\input this file; never hand-edit values.",
        "",
    ]
    md: list[str] = [
        "# NUMBERS — theory-section citable statistics",
        "",
        f"Generated by analysis job **{job_id}** from `{outdir}`.",
        "",
        "| macro | value | 95% CI | n | source CSV |",
        "|---|---|---|---|---|",
    ]
    for name, csv_base, stat, fmt in MACROS:
        row = _lookup(outdir, csv_base, stat)
        if row is None:
            missing.append(f"macro {name} ({csv_base}:{stat})")
            continue
        if name == "thTrapPromptFracOriginal":
            value = row["_frac"]
        elif name == "thTrapMeanCountAllPrompts":
            value = row["_count_all"]
        elif name == "thTrapMeanCountAmongHit":
            value = row["_count_hit"]
        else:
            value = row["value"]
        val_s = fmt.format(float(value))
        ci = (
            f"[{row['ci_lo']:.3f}, {row['ci_hi']:.3f}]"
            if pd.notna(row.get("ci_lo")) and pd.notna(row.get("ci_hi"))
            else "—"
        )
        n = int(row.get("n", 0)) if pd.notna(row.get("n")) else 0
        tex.append(
            f"\\newcommand{{\\{name}}}{{{val_s}}} "
            f"% {csv_base}.csv:{stat}; CI {ci}; n={n}; job {job_id}"
        )
        md.append(f"| \\{name} | {val_s} | {ci} | {n} | {csv_base}.csv ({stat}) |")

    (assets_dir / "theory_numbers.tex").write_text("\n".join(tex) + "\n")
    (assets_dir / "NUMBERS.md").write_text("\n".join(md) + "\n")
    (assets_dir / "README.md").write_text(README)
    missing += build_paper_tex(outdir, assets_dir, job_id)
    return missing
