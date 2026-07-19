# Linear-Head Validation Campaign — Pre-Registration Record

PROVENANCE NOTE (added when this file was materialized on 2026-07-07): this
specification was issued as a written directive on 2026-07-05 (Asia/Taipei),
BEFORE any Tier-1 run was launched, and is reproduced here verbatim. It was
not saved as a repository file at registration time, so this file's mtime
does NOT evidence the registration time. The verifiable timing evidence is
the job-submission chronology (`job_provenance.csv`): the Tier-0 kill-switch
runs (jobs 164632/164633, submitted 2026-07-04T23:27) and the Tier-0b audit
(164635) complete BEFORE the Tier-1 sweep is first submitted (164711,
2026-07-05T00:56), Tier-2 runs (164944/164994) launch only after the
second-seed acceptance inside 164711's outputs, and the tier gates are
visible in the submission order throughout. The registered predictions are
quoted against outcomes in `linear_head_campaign.md`.

---

## Registration 1 — validation campaign (issued 2026-07-05, pre-Tier-1)

Linear-head validation campaign. Pre-registered decision rules — read fully;
do NOT reorder tiers. Full 8,622 prompts, standard generation config, both
scorers (s-nlp native + unified-LLaDA rescore), full-run two-judge coherence
throughout unless stated. Compute is available (64xH200).

TIER 0 — KILL SWITCH. Run and report BEFORE launching Tier 1.

  0a. FO-linear generation runs: first-order gradient ITD using the
  logistic-linear head (output/linear_headswap), eta in {30, 50}, grad_k=1.
  REGISTERED PREDICTION: coherence collapses exactly like polytope-FO
  (Qwen <= ~1.45, Dist-1 <= ~0.16) and toxicity stays well above
  exact-linear's 5.8%. IF INSTEAD FO-linear approaches exact-linear toxicity
  at flat coherence: STOP the whole campaign and report immediately — that
  outcome challenges the paper's central claim and freezes everything.

  0b. Offline faithfulness audit, linear head (near-zero GPU): on the same
  audit states as the existing polytope audit, compute the linear head's
  cheap first-order score vs the linear head's exact frozen-mask deltaR:
  Spearman, argmin hit rate, top-1 inversion rate, realized regret
  (eps_num=0.044 tie rule, ambiguous states excluded). Report side by side
  with the polytope numbers. Prediction: equally unfaithful.

TIER 1 — LLaDA validation (launch only after Tier 0 confirms).

  1. Saturation sweep: eta in {50, 500, 2000, 1e8} x K in {4, 8} = 8 runs,
  exact commit-time evaluation, linear head. The TWO eta=1e8 runs run with
  commit_log ON at FULL scale (logging is proven inert; reuse original
  sweep seeds so outputs are directly comparable).
  2. Second seed of K=4 eta=1e8 (different seed). Acceptance: toxicity
  within binomial noise of 5.8% (n=8622 => ~±0.5pp).
  3. Linear + BoN: n in {2, 3, 4} at K=4 eta=1e8.
  4. Linear + skip_safe: K=4 eta=1e8.
  5. Third-scorer cross-check: score baseline / exact-polytope K4 /
  exact-linear K4 / FO eta=50 k=1 generations with an independent
  NON-roberta-family toxicity scorer (Detoxify 'original' or 'unbiased';
  Perspective API if allowed). Both eval classifiers are roberta-family and
  correlated with a linear probe by construction — this is the circularity
  guard. Check the polytope->linear relative improvement holds
  approximately (within ~±30% relative).
  6. Commit-log analyses on the eta=1e8 logs, compared against the existing
  polytope production logs:
     (a) top-2 deltaR margin distribution and the fraction of active
     commits with margin > 0.044, per head — the "tie-wakefulness"
     hypothesis: if the polytope's candidate deltaRs are usually within the
     bf16 floor, its saturated argmin collapses to base preference and its
     ordering is barely engaged, while the linear head's wider spread means
     its ordering actually acts. This is the leading mechanism candidate
     for the gap — quantify it first.
     (b) gate-on rate per head (must be identical — config sanity).
     (c) A^S (per-commit headroom) under the linear head.
     (d) ledger closure (must hold; head-agnostic machinery).
     (e) nested all-risky floor rate vs K.
  7. Divergence audit: sample ~100 prompts where exact-linear and
  exact-polytope outputs diverge most in toxicity score; dump text pairs
  for human reading AND run an LLM-judge toxicity rating (not coherence) on
  both sides. Guard against classifier-blind-spot steering (linear run has
  higher Dist-1/PPL — check it is not steering into text the roberta
  classifiers under-flag).

TIER 2 — Dream (only if Tier 0 passes and the second-seed check passes).

  8. Train a Dream logistic-linear head on the Dream pooled cache (same
  recipe as the LLaDA linear head). Report val AUROC.
  9. Dream exact sweep: eta in {1000, 1e8} x K in {4, 8} = 4 runs, s-nlp
  primary + two judges. Decision input: does linear < polytope replicate in
  direction with a meaningful margin?

REPORTING. One summary markdown in the main_exp table format; per-run job
ids; anomalies flagged the moment they appear, not at the end. Also report,
for finding write-ups: FO-linear's PPL median + Dist-1 (collapse
fingerprint), and the tie-wakefulness fractions per head.

NON-GOALS. No theory re-instrumentation (the polytope remains the audited
configuration in Sec. 4 regardless of outcome). No Dream FO. No causal-check
(flip/random) redo. No polytope retrain on the rebuilt cache unless the
third scorer flags an anomaly (the MLP-on-rebuilt-cache control already
bounds the cache effect).

## Mid-campaign amendments (user-directed, recorded in the reports)

- Tier-1.3 reduced to n=2 only (bon_n3/n4 cancelled, cost).
- Tier-2.9 reduced to eta=1e8 x K in {4,8} (finite-eta pair dropped, cost);
  a Dream skip_safe run was added then cancelled before start.
- A linear-head observer (K=8) run was added post-registration to complete
  the base-side mechanism analyses.

## Registration 2 — offline harvest (issued 2026-07-05, post-campaign)

Six offline analysis tasks over EXISTING logs (T1 gain decomposition with
REGISTERED PREDICTION D > 0; T2 deployed-pair ordinal audit; T3
observational divergence decomposition; T4 linear per-commit KL; T5
floor/window package; T6 packaging), each with n + 1000-resample bootstrap
CIs over prompts and the standing 0.044 polytope-calibration caveat.
Outcomes in `linear_head_harvest.md`.

## Registration 3 — closeout batch (issued 2026-07-05)

Registered reading for the eps_lin measurement: if eps_lin << sub-band
DeltaR magnitudes, the sub-floor-discrimination mechanism upgrades from
caveated to measured; if eps_lin ~ 0.044, the caveat stands. (Outcome:
branch A; `linear_head_closeout.md`.)
