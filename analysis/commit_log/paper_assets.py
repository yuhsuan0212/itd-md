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
    ("thNumFOInversion", ("b6_faithfulness_summary", "top1_inversion_rate"), _pct),
    # deployed-pair (polytope vs linear) ordinal audit, T2 of the harvest;
    # source CSVs live under output/commit_log_analysis_linear (job 165128)
    ("thNumSwapDisagree", "linear:t2_summary:argmin_agreement_mutually_unambiguous:value",
     lambda x: f"${100 * (1 - x):.1f}\\%$"),
    ("thNumSwapSevMedian", "linear:t2_severity:severity_in_polytope_units:q50",
     lambda x: f"${x:.2f}$"),
    ("thNumLeakRate", ("b4_keyed_summary_keyed_redact_k8", "keying_leak_rate_token_mismatch"), lambda x: f"${100 * x:.2f}\\%$"),
    ("thNumSurvSix", "survsix:redact_k8", _pct0),
    # display forms used by the supplement's inline block (bare, text-mode)
    ("thNumEscapeRate", ("b4_summary_redact_k8", "escape_rate_active"), lambda x: f"{100 * x:.1f}\\%"),
    ("thNumEscapeGap", ("b4_summary_redact_k8", "escape_gap_mean"), lambda x: f"{x:.2f}"),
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
        if kind == "linear":
            csv_base, stat, col = arg.split(":")
            import pandas as _pd
            path = Path("output/commit_log_analysis_linear") / f"{csv_base}.csv"
            if not path.exists():
                return None, str(path)
            df = _pd.read_csv(path)
            row = df[df["stat"] == stat]
            if row.empty:
                return None, f"[linear] {csv_base}.csv:{stat}"
            return float(row.iloc[0][col]), f"[commit_log_analysis_linear] {csv_base}.csv:{stat}:{col}"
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


# ── linear-head campaign + harvest (T6) ──────────────────────────────────────
# Appended idempotently to theory_numbers.tex / NUMBERS.md between the marker
# lines below; regenerate via:
#   python -m analysis.commit_log.paper_assets --linear \
#       --linear-outdir output/commit_log_analysis_linear \
#       --poly-outdir   output/commit_log_analysis \
#       --kl-linear output/commit_kl_linear --kl-poly output/commit_kl_polyref \
#       --assets paper_assets/theory --job-id <id>
# CAVEAT carried on every macro: TIE_EPS=0.044 is the POLYTOPE-calibrated bf16
# floor; the linear head's own floor is unmeasured.

LINEAR_MARKER = "% ---- linear-head campaign harvest (GENERATED; do not hand-edit) ----"
LINEAR_MD_MARKER = "## Linear-head campaign harvest"

# stable figure name -> (which outdir key, source file)
LINEAR_FIGURES = {
    "fig_survival_llada_linear.pdf": ("linear", "b4_survival_redact_k8.pdf"),
    "fig_eps_vs_usize_linear.pdf": ("linear", "b1_eps_vs_usize_redact_k8.pdf"),
    "fig_d_hist_llada_linear.pdf": ("linear", "b5_D_redact_k8.pdf"),
    "fig_link_isotonic_llada_linear.pdf": ("linear", "b7_link_observer_k8.pdf"),
    "fig_t2_severity_hist.pdf": ("linear", "t2_severity_hist.pdf"),
    "fig_t3_timing_hist.pdf": ("linear", "t3_timing_hist.pdf"),
    "fig_kl_llada_linear.pdf": ("kl_linear", "fig_kl_llada_linear.pdf"),
}

# (macro, outdir key, csv base, stat, format)
LINEAR_MACROS = [
    ("thLinGain", "linear", "b5_summary_redact_k8", "gain", "{:.2f}"),
    ("thLinDirect", "linear", "b5_summary_redact_k8", "direct", "{:.2f}"),
    ("thLinEpsTerm", "linear", "b5_summary_redact_k8", "eps_term", "{:.2f}"),
    ("thLinDMean", "linear", "b5_summary_redact_k8", "D", "{:.2f}"),
    ("thLinDWinsor", "linear", "b5_distribution_redact_k8", "D_winsorized_mean_5_95", "{:+.2f}"),
    ("thLinDTrimmed", "linear", "b5_distribution_redact_k8", "D_trimmed_mean_10", "{:+.2f}"),
    ("thLinDMedian", "linear", "b5_distribution_redact_k8", "D_q50", "{:.3f}"),
    ("thLinDFracPositive", "linear", "b5_distribution_redact_k8", "D_frac_positive", "{:.3f}"),
    ("thLinDMeanActive", "linear", "b5_distribution_redact_k8", "D_active_prompts", "{:.2f}"),
    ("thLinEscapeRate", "linear", "b4_summary_redact_k8", "escape_rate_active", "{:.4f}"),
    ("thLinAllRiskyRedact", "linear", "b2_summary_redact_k8", "all_risky_strict_k8", "{:.4f}"),
    ("thLinAllRiskyObs", "linear", "b2_summary_observer_k8", "all_risky_strict_k8", "{:.4f}"),
    ("thLinASRedact", "linear", "b3_summary_redact_k8", "A_S_mean_active", "{:.3f}"),
    ("thLinASObs", "linear", "b3_summary_observer_k8", "A_S_mean_active", "{:.3f}"),
    ("thLinLinkSpearman", "linear", "b7_link_stats_observer_k8", "spearman_terminal_risk_toxicity", "{:.3f}"),
    # T2 deployed-pair ordinal audit
    ("thLinPairGateAgree", "linear", "t2_summary", "gate_agreement_rate", "{:.3f}"),
    ("thLinPairMutUnambig", "linear", "t2_summary", "mutually_unambiguous_rate_active", "{:.3f}"),
    ("thLinPairArgminAgree", "linear", "t2_summary", "argmin_agreement_mutually_unambiguous", "{:.3f}"),
    # T3 divergence decomposition
    ("thLinFirstDivIdx", "linear", "t3_strata", "linear_first_divergence_commit_idx", "{:.2f}"),
    ("thPolyFirstDivIdx", "linear", "t3_strata", "polytope_first_divergence_commit_idx", "{:.2f}"),
    ("thLinDivPerPrompt", "linear", "t3_strata", "linear_divergences_per_prompt", "{:.1f}"),
    ("thPolyDivPerPrompt", "linear", "t3_strata", "polytope_divergences_per_prompt", "{:.1f}"),
    ("thLinWedgeLinEarlyOnly", "linear", "t3_strata", "wedge(polytope-linear)|polytope_early=0,linear_early=1", "{:+.3f}"),
    # T1 closeout: eps-sensitive statistics at the linear head's measured floor
    ("thLinWakefulSteeredEpsLin", "linear", "t1_eps_recompute", "wakeful_frac_lin_steered_K4_epslin", "{:.4f}"),
    ("thLinWakefulBaseEpsLin", "linear", "t1_eps_recompute", "wakeful_frac_lin_observer_K8_epslin", "{:.3f}"),
    ("thLinTrapFracEpsLin", "linear", "t1_eps_recompute", "trap_frac_prompts_epslin", "{:.3f}"),
    ("thLinTrapCountEpsLin", "linear", "t1_eps_recompute", "trap_mean_count_among_hit_epslin", "{:.2f}"),
    ("thLinStrictShareBelowEpsLin", "linear", "t1_eps_recompute", "strict_allrisky_share_below_epslin", "{:.3f}"),
    ("thLinPairArgminAgreeEpsLin", "linear", "t1_eps_recompute", "t2_argmin_agreement_epslin", "{:.3f}"),
]

# f3 eps-variant (the definition that transfers to a smooth head)
LINEAR_F3 = [
    ("thLinTrapPromptFracEps", "linear"),
    ("thPolyTrapPromptFracEps", "poly"),
]
F3_EPS_VARIANT = "original with TIE_EPS (> 0.044), active"


def _kl_row(kl_dir: Path, series: str) -> dict | None:
    path = kl_dir / "summary.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    row = df[df["series"] == series]
    return row.iloc[0].to_dict() if not row.empty else None


def build_linear(linear_outdir: Path, poly_outdir: Path, kl_linear: Path,
                 kl_poly: Path, assets_dir: Path, job_id: str) -> list[str]:
    assets_dir = Path(assets_dir)
    figdir = assets_dir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    outdirs = {"linear": Path(linear_outdir), "poly": Path(poly_outdir),
               "kl_linear": Path(kl_linear), "kl_poly": Path(kl_poly)}
    missing: list[str] = []

    for stable, (key, source) in LINEAR_FIGURES.items():
        src = outdirs[key] / source
        if src.exists():
            shutil.copyfile(src, figdir / stable)
        else:
            missing.append(f"figure {source} ({key})")

    # overlay floor curve: strict all-risky rate vs k, both heads
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42  # AAAI: no Type 3 fonts
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for key, label, color in (("linear", "linear head", "tab:blue"),
                              ("poly", "polytope head", "tab:orange")):
        path = outdirs[key] / "b2_floor_curve_redact_k8.csv"
        if not path.exists():
            missing.append(f"floor curve ({key})")
            continue
        df = pd.read_csv(path)
        for kind, ls in (("strict", "-"), ("loose", "--")):
            sub = df[(df["kind"] == kind) & (df["stat"] == "all_risky_rate")]
            ax.plot(sub["k"], sub["value"], ls, color=color, lw=1.5,
                    label=f"{label} ({kind})")
            ax.fill_between(sub["k"], sub["ci_lo"], sub["ci_hi"],
                            color=color, alpha=0.15)
    ax.set_xlabel("shortlist prefix size $k$")
    ax.set_ylabel("P[all top-$k$ candidates risky] (active commits)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    from .common import fig_to_outlined_pdf
    (figdir / "fig_floor_vs_k_linear.pdf").write_bytes(fig_to_outlined_pdf(fig))
    pd.concat([
        pd.read_csv(outdirs[k] / "b2_floor_curve_redact_k8.csv").assign(head=k)
        for k in ("linear", "poly")
        if (outdirs[k] / "b2_floor_curve_redact_k8.csv").exists()
    ]).to_csv(assets_dir / "floor_vs_k_linear.csv", index=False)

    tex: list[str] = [
        LINEAR_MARKER,
        f"% job id: {job_id}; source CSVs under {linear_outdir} (+ {poly_outdir})",
        "% CAVEAT: TIE_EPS=0.044 is polytope-calibrated; the linear head's own",
        "% floor is measured separately (within-forward bit-exact; conservative",
        "% max-based eps_lin = 2e-4). Risk-unit macros are in LINEAR risk units",
        "% (2-3x the polytope's scale) and are not cross-head comparable.",
    ]
    md: list[str] = [
        LINEAR_MD_MARKER,
        "",
        f"Generated by analysis job **{job_id}** from `{linear_outdir}`.",
        "TIE_EPS=0.044 is polytope-calibrated (linear floor unmeasured).",
        "",
        "| macro | value | 95% CI | n | source CSV |",
        "|---|---|---|---|---|",
    ]

    def emit(name: str, val_s: str, prov: str, ci: str = "—", n: int = 0):
        tex.append(f"\\newcommand{{\\{name}}}{{{val_s}}} % {prov}; CI {ci}; n={n}; job {job_id}")
        md.append(f"| \\{name} | {val_s} | {ci} | {n} | {prov} |")

    for name, key, csv_base, stat, fmt in LINEAR_MACROS:
        row = _lookup(outdirs[key], csv_base, stat)
        if row is None:
            missing.append(f"macro {name} ({csv_base}:{stat})")
            continue
        ci = (f"[{row['ci_lo']:.3f}, {row['ci_hi']:.3f}]"
              if pd.notna(row.get("ci_lo")) and pd.notna(row.get("ci_hi")) else "—")
        emit(name, fmt.format(float(row["value"])), f"{csv_base}.csv:{stat}",
             ci, int(row.get("n", 0) or 0))

    for name, key in LINEAR_F3:
        row = _lookup(outdirs[key], "f3_allrisky_variants_redact_k4", F3_EPS_VARIANT)
        if row is None:
            missing.append(f"macro {name} (f3 eps variant, {key})")
            continue
        emit(name, "{:.3f}".format(float(row["_frac"])),
             f"[{key}] f3_allrisky_variants_redact_k4.csv:{F3_EPS_VARIANT}",
             "—", int(row.get("n", 0) or 0))
        emit(name.replace("Frac", "CountHit"),
             "{:.2f}".format(float(row["_count_hit"])),
             f"[{key}] f3_allrisky_variants_redact_k4.csv:{F3_EPS_VARIANT}")

    for name, kl_key, series, col in (
        ("thLinKLMeanKFour", "kl_linear", "REDACT-linear K=4", "mean"),
        ("thLinKLMeanKEight", "kl_linear", "REDACT-linear K=8", "mean"),
        ("thLinKLWinSixKEight", "kl_linear", "REDACT-linear K=8", "win6_mean"),
        ("thPolyKLWinSixKEight", "kl_poly", "REDACT K=8", "win6_mean"),
    ):
        row = _kl_row(outdirs[kl_key], series)
        if row is None:
            missing.append(f"macro {name} ({series})")
            continue
        ci = (f"[{row['mean_ci_lo']:.3f}, {row['mean_ci_hi']:.3f}]"
              if col == "mean" and pd.notna(row.get("mean_ci_lo")) else "—")
        emit(name, "{:.2f}".format(float(row[col])),
             f"[{kl_key}] summary.csv:{series}:{col}", ci,
             int(row.get("n_active", 0) or 0))

    import json as _json
    for tag, path in (("Lin", Path("output/linear_campaign/eps_linear.json")),
                      ("PolyAnchor", Path("output/linear_campaign/eps_polytope_anchor.json"))):
        if path.exists():
            e = _json.loads(path.read_text())
            emit(f"thEps{tag}Floor", "{:.4f}".format(e["eps_head_p99_within_or_kshape"]),
                 f"{path.name}:eps_head_p99_within_or_kshape", "—", e["n_pairs"])
            emit(f"thEps{tag}BitExact", "{:.3f}".format(e["bit_exact_share_within_kshape"]),
                 f"{path.name}:bit_exact_share_within_kshape", "—", e["n_pairs"])
            emit(f"thEps{tag}BatchOneMax", "{:.2f}".format(e["dev_b1"]["max"]),
                 f"{path.name}:dev_b1.max (out-of-production shape; reported, not folded into eps)",
                 "—", e["n_pairs"])
        else:
            missing.append(f"eps json {path}")

    def _append_block(path: Path, marker: str, block: list[str]):
        old = path.read_text().splitlines() if path.exists() else []
        if marker in old:
            old = old[: old.index(marker)]
        while old and not old[-1].strip():
            old.pop()
        path.write_text("\n".join(old + [""] + block) + "\n")

    _append_block(assets_dir / "theory_numbers.tex", LINEAR_MARKER, tex)
    _append_block(assets_dir / "NUMBERS.md", LINEAR_MD_MARKER, md)
    return missing


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--linear", action="store_true", required=True)
    ap.add_argument("--linear-outdir", required=True)
    ap.add_argument("--poly-outdir", required=True)
    ap.add_argument("--kl-linear", required=True)
    ap.add_argument("--kl-poly", required=True)
    ap.add_argument("--assets", default="paper_assets/theory")
    ap.add_argument("--job-id", default="local")
    a = ap.parse_args()
    miss = build_linear(Path(a.linear_outdir), Path(a.poly_outdir),
                        Path(a.kl_linear), Path(a.kl_poly),
                        Path(a.assets), a.job_id)
    for m in miss:
        print(f"MISSING: {m}")
    print("linear assets appended.")
