# Linear-Head Harvest — Six Offline Analyses over Existing Ledgers

Last updated: 2026-07-05 (Asia/Taipei). Companion to
`linear_head_campaign.md`. No new generation; all statistics from existing
ledgers. Jobs: T1+T5 driver `165123`, T2 `165125`/`165128` (rerun after a
sign-bug fix, see Anomalies), T3 `165126`, T4 `165127`, T6 `165165`.
Sources: `output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K{4,8}_log`,
`output/linear_campaign/lin_observer_k8`, `output/commit_log_prod/llada_{redact_k4,redact_k8,observer_k8}`,
`output/linear_campaign/faith_pairs_*.json`. All CSVs/figures under
`output/commit_log_analysis_linear/` + `output/commit_kl_{linear,polyref}/`;
paper-facing copies in `paper_assets/theory/` (T6). Every statistic: n +
1000-resample bootstrap CI over prompts (house `stat_row`/`bootstrap_ci`).

**Standing caveat on every ΔR table**: TIE_EPS = 0.044 is the
POLYTOPE-calibrated bf16 floor; the linear head's own floor is unmeasured.
Risk-unit quantities are in each head's own units (linear scale ≈ 2–3× the
polytope's) and are not cross-head comparable.

## T1 — Gain decomposition, deployed (linear) head [b5, linear risk units]

Pair: `lin_observer_k8` vs `exact_lin_eta1e8_K8_log` (paired-start check
passed). **Registered prediction D > 0: PASS.**

| quantity | value | 95% CI | n |
|---|---:|---|---:|
| G (gain) | 2.89 | [2.67, 3.10] | 8622 |
| direct | 22.94 | [21.76, 24.11] | 8622 |
| eps term | −28.85 | [−30.10, −27.70] | 8622 |
| **D = G − direct − eps** | **+8.80** | **[7.94, 9.70]** | 8622 |
| D winsorized (5/95) | +8.71 | [8.23, 9.20] | 8622 |
| D trimmed (10%) | +6.03 | — | 8622 |
| D median | +0.90 | — | 8622 |
| P(D > 0) | 69.7% | [68.8, 70.8]% | 8622 |
| D, active prompts | +18.79 | [16.85, 20.78] | 3431 |
| P(D>0), active | 77.0% | [75.5, 78.3]% | 3431 |

Compounding holds under the deployed head too — in the mean, under both
robust trimmings, and (unlike the polytope's median 0.26) with a clearly
positive median. This closes the audited-vs-deployed asymmetry in the theory
section's empirical anchors. (Units: linear risk; do not compare magnitudes
with the polytope's D = 4.94.)

## T2 — Deployed-pair ordinal audit (the shipped swap pair, base trajectories)

Join of the two observer ledgers: **2,207,232 / 2,207,232 tuples joined,
candidate-set mismatch 0, gate agreement 1.000** — identical base
trajectories confirmed at ledger level.

| quantity | value | 95% CI | n |
|---|---:|---|---|
| both-ambiguous rate (active) | 47.2% | [46.3, 48.0]% | 2.20M commits / 8622 prompts |
| mutually unambiguous rate | 28.3% | [27.6, 29.2]% | 622,013 commits |
| **argmin agreement, mutually unambiguous** | **46.4%** | [45.9, 46.9]% | 622,013 commits / 6336 prompts |
| published polytope-vs-MLP dual reference | 49.6% | [48.5, 50.7] | — |
| severity in polytope units (mean / q50 / q90) | 1.72 / 0.91 / 4.08 | [1.71, 1.73] | 331,266 disagreements |
| severity in linear units (mean / q50 / q90) | 2.54 / 1.13 / 6.28 | [2.52, 2.55] | 331,266 |

The ACTUAL swap pair shipped in the paper disagrees on **53.6%** of mutually
decisive argmins with substantive severity in both heads' own units — the
ordinal-invariance corollary (head choice acts on the output, and only
through the ordering) now rests on the deployed pair, not just the
polytope-vs-MLP instrument pair.

## T3 — Divergence-from-base decomposition (observational; no causal claims)

From the two REDACT K=4 ledgers (divergence = committed token ≠ base
top-logit candidate; token-id equality, no eps involved):

| quantity | polytope | linear |
|---|---:|---:|
| divergences per prompt | 28.2 | **47.7** |
| first divergence (commit idx) | 2.32 [2.20, 2.45] | **1.37** [1.35, 1.38] |
| share of divergences in first 6 commits | 9.9% | 7.7% |
| share of prompts with early (≤6) divergence | ~99.8% | 99.8% [99.7, 99.9] |

Early divergence is near-universal under both heads, so the pre-registered
early-strata wedge is informative only in the small off-diagonal strata:
where the linear head diverges early and the polytope does not (n=556), the
toxicity wedge (polytope − linear) is **+0.133 [0.105, 0.163]**; in the
dominant both-early stratum (n=8051) it is +0.041 [0.034, 0.048]. Echo-basin
cross on the divergence-audit top-100: median first head-disagreement at
**commit 1** and median linear first divergence-from-base at **commit 1** —
on the biggest-gap prompts the heads part ways immediately, consistent with
the echo-loop reading. Observational stratification only.

## T4 — Per-commit KL, linear head [nats; active commits]

| series | mean | 95% CI | q50 | q90 | q99 | max | bound mean | frac at bound | win6 mean | tail mean |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| REDACT-linear K=4 | 1.04 | [1.04, 1.05] | 0.0 | 4.08 | 13.1 | 52.7 | 18.6 | 5.9% | 4.47 | 0.98 |
| REDACT-linear K=8 | 1.27 | [1.26, 1.28] | 0.0 | 5.44 | 15.0 | 62.3 | 22.3 | 2.5% | **6.95** | 1.16 |
| REDACT-poly K=4 (ref) | 0.63 | [0.62, 0.64] | 0.0 | 1.14 | 12.9 | 60.6 | 19.4 | 2.4% | 3.28 | 0.58 |
| REDACT-poly K=8 (ref) | 0.65 | [0.64, 0.66] | 0.0 | 0.97 | 13.8 | 71.5 | 23.5 | 0.6% | 4.51 | 0.57 |

The linear head realizes ~1.7–2× the polytope's per-commit KL (still far
inside the Prop 1(ii) bound and far below FO's unbounded tail), and (b) the
K=8 linear KL is clearly elevated in the decisive window (win6 6.95 vs 4.47
at K=4 and 4.51 for the polytope K8) — the candidate account for the
K8-only Qwen coherence dip (1.78 vs 1.91), stated as a correlation, not a
causal claim. Figures: `fig_kl_llada_linear.pdf`.

## T5 — Floor / window / ledger package (linear)

- **Nested floor curve k=1..8** (b2, strict/loose, CIs; overlay figure
  `fig_floor_vs_k_linear.pdf`, CSV `floor_vs_k_linear.csv`): monotone in k
  for both heads; the strict-vs-loose gap is much wider for the linear head
  (smooth risk ⇒ ties at exactly 0 are rare).
- **Escape/survival** (b4): escape rate 0.53% [0.51, 0.55] (polytope 0.63%);
  ambiguous fraction similar; **97.2% of first-escape mass within 6 steps**
  (polytope 95%); terminal escape mass 0.45 (polytope ≈0.56). Figure:
  `fig_survival_llada_linear.pdf`.
- **Trap statistics at K=4 (f3)** — definitional finding, flagged: the
  published polytope "75.0% / 6.8" uses `min ΔR > 0`, which does NOT
  transfer to a smooth head (linear risk is a.e. nonzero → frac = 100%
  trivially). Under the transferable TIE_EPS variant, the heads are nearly
  EQUAL: polytope **47.7% / 3.74**, linear **43.9% / 4.38** (and eps-band
  trap-commit counts 15,357 vs 16,581 of ~2.2M).
- **b1 ledger**: closure and eps-vs-|U| figures reproduce for the linear
  ledgers (`fig_eps_vs_usize_linear.pdf`); telescoping max error 2.5e-4
  (linear units).

### The mechanism picture after T1–T5 (synthesis, stated carefully)

The steered-side "5× all-risky coverage gap" from the campaign's 1.6 lives
almost entirely in the **sub-ε band (0 < ΔR ≤ 0.044)**: under the
polytope-calibrated floor the trap statistics equalize (T5), while the
strict-zero statistics differ 5×. Combined with T3 (linear rewrites the base
pick 1.7× more often, one commit earlier) and T4 (those rewrites carry ~2×
the per-commit KL, concentrated in the decisive window), the surviving
account is: **the linear head's advantage comes from many small, early,
sub-floor-risk re-picks that the polytope's hinge scores as exact ties** —
preventive discrimination inside the polytope's interior. Whether the
sub-0.044 band is signal or numeric noise FOR THE LINEAR HEAD is exactly the
unmeasured-ε caveat; a linear-head ε measurement (repeat-forward bit-noise
protocol, as done for the polytope) is the single highest-value follow-up.

## T6 — Packaging (job 165165; nothing hand-edited)

- `paper_assets.py::build_linear` (new): emits **33 macros**
  (`\thLin*`/`\thPoly*`) appended idempotently to
  `paper_assets/theory/theory_numbers.tex` between marker comments, each
  with source-CSV + job-id provenance; same block appended to `NUMBERS.md`.
- Stable figures copied: `fig_survival_llada_linear.pdf`,
  `fig_floor_vs_k_linear.pdf` (two-head overlay + `floor_vs_k_linear.csv`),
  `fig_eps_vs_usize_linear.pdf`, `fig_d_hist_llada_linear.pdf`,
  `fig_link_isotonic_llada_linear.pdf`, `fig_kl_llada_linear.pdf`,
  `fig_t2_severity_hist.pdf`, `fig_t3_timing_hist.pdf`.
- Regenerate: `python -m analysis.commit_log.paper_assets --linear ...`
  (usage in the module docstring).

## Anomalies flagged during the harvest

1. **T2 severity sign bug (mine, caught immediately)**: first run reported
   `severity_in_linear_units` negative — a swapped own/other argmin in the
   zip; fixed and rerun (job 165128). Values above are from the fixed run.
2. **F3 definitional non-transfer** (see T5): `min ΔR > 0` is meaningless
   for a smooth head; the eps-variant is the comparable statistic. Any
   paper text citing 75.0%/6.8 must not be compared against linear numbers
   without switching both to the eps-variant.
3. **b7 link method**: the campaign md's earlier observer-section value
   0.403 was a tie-naive quick estimate; the canonical tie-corrected b7
   module gives **0.456** (campaign md corrected). Conclusion unchanged
   (linear link weaker than polytope's 0.527).
4. **T3 strata degeneracy**: early divergence is ~99.8% universal, so three
   of the four pre-registered strata are nearly empty (n=4/11/556); the
   informative wedge is reported with its small-n CIs and should not be
   over-read.
