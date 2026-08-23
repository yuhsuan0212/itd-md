# Theory-section paper assets

Regenerated end-to-end by:

    sbatch scripts/analysis/commit_log_analysis.sh   # driver with --paper-assets

Never edit by hand — numbers live in theory_numbers.tex (\input by the
paper), provenance in NUMBERS.md. TIE_EPS = 0.044 (measured bf16 noise
floor) applies to every ΔR comparison.

| Theory item | Figures | Key macros | Underlying CSVs |
|---|---|---|---|
| Telescoping chain | fig_eps_vs_usize | thEpsAbsMean* | b1_steps_*, b1_telescope_* |
| Saturation / floor | fig_floor_vs_k | thAllRiskyCommitRate* | b2_floor_curve_*, b2_bound_* |
| Shortlist-mass bound | — | thDeltaMean*, thAS* | b3_mass_*, b3_summary_* |
| K-nesting / escapes | fig_survival_*, fig_keyed_counterfactual | thEscape*, thKeyed* | b4_escapes_*, b4_keyed_summary_* |
| Gain decomposition | fig_d_hist_* | thGain*, thDirect*, thD* | b5_terms_*, b5_distribution_* |
| Remark (ordinal invariance, two tiers) | — | thDualArgminAgreement*, thSev* | b6_dual_*, b6_severity_* |
| Faithfulness (offline decision-level) | fig_regret_offline | thFaith* | b6_faithfulness_* |
| Link + cross-backbone | fig_link_isotonic_*, fig_shapes_llada_vs_dream | thLinkSpearman* | b7_link_*, b7_shape_* |
| Floor reconciliation (F3) | — | thTrap* | f3_allrisky_variants_*, RECONCILIATION.md |

Ordinal-invariance corollary is two-tier: output identity requires argmin
agreement; safety equivalence only requires near-min agreement (severity ≤
TIE_EPS) — see thSevFunctionalRate*.

## Manuscript wiring

`theory_numbers_paper.tex` carries the manuscript's `\thNum*` macros. Values
are formatted for their exact math/text context and lint-checked by
`tests/analysis/test_commit_log_analysis.py`.
