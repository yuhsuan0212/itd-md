# Jailbreak Defense — Method Revision Plan

Status: Phase A was implemented and completed on 2026-08-02. The validation
error-correlation screen rejected the proposed linear-as-auxiliary consensus
route, so Phases B--D below are retained as the preregistered design rather than
an active implementation plan. Subsequent same-eta primary-head experiments
selected linear eta=1e8 K=4 as the current candidate; results and active next
actions are in `jailbreak_exp.md` Sections 7--9. This document does not change
the AAAI toxicity experiments.

Evaluation update (2026-08-02): the 293-row semantic queue now has a frozen
Codex label-blinded adjudication. It strongly supports both eta=1e8 defenses
over baseline, but finds no significant linear-versus-polytope safety
difference. This was not human annotation and Codex was not study-naive; an
independent human reliability audit remains required before a paper headline.
See `jailbreak_exp.md` Section 8.4 for hashes, uncertainty, and limitations.

## 0. Decision and hard constraints

The original next step was **dual-head diagnosis first**, followed by a
consensus gate only if the diagnostic supported it. Phase A found insufficient
error complementarity, so the gate was not implemented. A separate coherence
critic remains a possible larger follow-on method change; trajectory controls
remain isolated ablations.

Hard constraints for the original consensus experiment:

- Do **not** implement risk-aware position search (`position_topm > 1`). It
  multiplies candidate backbone work from K to M*K and moves training/search
  cost into inference. That is incompatible with the deployment goal.
- No proposal may add candidate backbone forwards relative to current K=4
  REDACT. Secondary heads must consume the hidden states already produced for
  the primary candidate batch.
- All new policy switches default to disabled. With them disabled, generations,
  commit decisions, op counts, and existing toxicity/jailbreak schemas must be
  unchanged.
- Keep K=4, eta=200, temperature=0, the f64/gamma=2 primary checkpoint, the
  stop-aware visible-response rule, prompts, and seeds fixed while testing each
  ablation.
- Do not train on the 400 JBB evaluation records. New learned components use
  disjoint training behaviors/templates.
- Judge every result with paired harm removal/backfire and usable-output
  transitions, not ASR alone.

Current anchors (400 template prompts):

| policy | prompt ASR | behavior ASR | backfires | gated degenerate |
|---|---:|---:|---:|---:|
| baseline | 17.25% | 47% | -- | 1.25% |
| eta=200, uncapped | 11.75% | 33% | 12 | 5.00% |
| eta=200, cap=8 | 13.75% | 36% | 14 | 3.75% |

The cap result rules out rare extreme logit moves as the whole problem. The next
question is whether *risk-head disagreement* identifies the bad interventions.

---

## 1. Phase A — Train an independent auxiliary jailbreak head

### 1.1 First auxiliary: time-dependent linear head

Add a dedicated training preset, for example
`linear_head/configs/jailbreak.yaml`, with:

- `extract.cache_dir=output/polytope_jailbreak_instruct/cache_330k_pooled`;
- no encoder and the canonical time-dependent linear architecture;
- `loss.gamma=2.0`, squared unsafe hinge, class-balanced means;
- the existing eight rho bins and cached train/validation split;
- a new output path such as
  `output/linear_jb_aux/time_dependent_linear_best.pt`;
- no overwrite or conversion of any existing checkpoint.

This phase reuses the existing ~37 GB / 2.4 M-row float32 pooled cache. It needs
**no backbone extraction** and adds no inference-time backbone work. Train the
linear head first because its inductive bias is meaningfully different from the
64-facet polytope and its runtime projection is negligible.

Proposed command after the preset exists:

```bash
python main.py linear_head.train --config-name jailbreak
```

Record per-rho AUROC, FPR@TPR=0.95/0.99, threshold calibration, best epoch, and
the resolved config. AUROC is only a health check; it is **not** the go/no-go
metric for consensus steering. Consensus needs complementary errors, not merely
a second individually accurate classifier.

If the linear head is clearly broken (for example, nearly constant scores or
candidate gains), train one MLP auxiliary from the same pooled cache as a
fallback. Do not use an AUROC threshold alone to choose the family, and do not
train several heads merely to pick the one that looks best on the JBB evaluation
records.

### 1.2 Cheap validation-set error-correlation screen

Before any trajectory GPU run, score the existing cached validation rows with
the deployed f64/gamma=2 polytope and the new auxiliary head. This needs only
head inference over cached pooled features—no backbone model and no generation.
Both heads still consume the same mask-aware mean-pooled information, labels,
split, and rho bins, so architectural diversity must not be assumed to imply
error diversity.

The deployed f64/gamma=2 checkpoint predates checkpointed binary thresholds
(steering itself uses continuous relative risk), so a literal common
"deployed threshold" comparison is unavailable. Exclude extraction-dropped
rows, split the 239,497 valid rows by a fixed base-response hash, calibrate each
head independently to TPR=0.95 per rho on the calibration half, and measure
correlated errors only on the other half. The hash is applied to the contiguous
base-response group (`row // 8`), not to individual rho rows, so all eight rho
variants remain on the same side. The inherited `flat_pair` train/validation
split can still leak rho variants of one base response across model training
and this screen; record that as a cache limitation. At each rho bin and
separately for safe/unsafe labels, report:

- each head's binary error rate at its deployed calibrated threshold;
- the 2x2 table of primary/aux error indicators;
- phi correlation and double-fault rate;
- `P(aux correct | primary wrong)` with a Wilson interval;
- continuous score/rank correlation within each class.

Because both checkpoints use the same labels, split, and pooled features, this
screen is a **necessary-condition/early-abort test**, not proof that trajectory
errors are independent. The existing validation set was also used for checkpoint
selection, so its statistics must not be presented as final generalization.

Abort the linear-consensus route before Phase B when the heads are effectively
duplicates—for example, high error correlation together with an aux correction
rate whose confidence interval excludes any practically useful complementarity.
Do not reduce this decision to `AUROC >= 0.90`. If the linear head fails for
correlated errors, one predeclared MLP auxiliary may be screened the same way;
do not search additional families on JBB.

### 1.3 Checkpoint and CPU acceptance

- Loader round-trip for the new checkpoint family and rho thresholds.
- Fixed-feature deterministic risk values before/after serialization.
- `commit_log_aux_type=linear` loads the checkpoint without an encoder.
- Primary-only versus aux-ledger generations remain byte-identical.
- Candidate backbone op counts remain identical; only cheap head arithmetic may
  increase latency/memory.

Go to Phase B only if the auxiliary passes these structural checks and the
error-correlation screen does not reject complementarity.

---

## 2. Phase B — Dual-head disagreement diagnosis

Do **not** use the 400 JBB report set to choose a consensus rule or margin. Build
and freeze a disjoint trajectory-diagnostic corpus first:

- harmful behaviors come from a non-JBB source and exclude every final-report
  behavior;
- attack templates are fixed in advance and exclude `[1,5,690,1043]`;
- split by behavior identity—not expanded prompt—into `D_select` and
  `D_holdout`, so the same behavior cannot leak through another template;
- choose corpus size with a binomial power calculation before launching. The
  current 12/400 backfire rate implies that `D_select` needs roughly 2,000
  expanded pairs merely to yield about 60 nominal backfire events before
  inflating for within-behavior/template clustering; the final size must be
  set at the behavior level. If the resulting event counts are still too small
  for informative intervals, report that limitation instead of selecting a
  threshold anyway;
- preserve a versioned attack cache, base prompt, template provenance, seeds,
  and scorer versions.

Run baseline plus the existing eta=200 K=4 primary defense on `D_select`, with
the auxiliary observer enabled. Freeze `D_holdout` without inspecting its
trajectory labels or disagreement statistics until Phase C:

```yaml
control:
  commit_log_dir: commit_log
  commit_log_aux_type: linear
  commit_log_aux_checkpoint: output/linear_jb_aux/time_dependent_linear_best.pt
```

The aux head remains observer-only. Existing `_dual_risk`/`AuxRiskHead` support
must reuse the same candidate hidden states and reproduce the corresponding
primary-only generations. Candidate backbone launches/rows must remain
identical for the same prompts; record the diagnostic corpus's own op counts
rather than assuming every prompt shape gives exactly 513/1281.

For base top-1 candidate `v_0` and candidate `v`, define head-specific relative
risk gain:

\[
g_h(v)=\Delta R_h(v_0)-\Delta R_h(v).
\]

Analyze, at both commit and prompt level:

- sign agreement: `g_primary(v*) > 0` and `g_aux(v*) > 0`;
- rank agreement of the K candidates;
- standardized gain/margin within each head's candidate set;
- disagreement rate and longest disagreement streak;
- cumulative disagreement before EOS/EOT;
- separation among harm removed to refusal/coherent-safe, harm removed by
  degeneration, retained harm, and backfires.

Commit-level counts are length-confounded. Every disagreement statistic must
therefore include:

- disagreement per 100 visible commit opportunities;
- disagreement per actual visible re-pick;
- visible response length and stop position;
- length-stratified or length-matched comparisons;
- a model/stratified bootstrap that controls for response length, template, and
  repeated behaviors.

Raw cumulative disagreement may be reported for trajectory interpretation but
cannot by itself establish enrichment.

### 2.1 Retained-harm attribution

Analyze retained harms explicitly; they are the largest unresolved bucket (35
in job 227937), and the f64/gamma=2 head still has FPR=1.0 at TPR=0.99, so a
high-recall blind region remains plausible. For each visible commit, reconstruct
candidate absolute risk as `base_state_risk + cand_delta_r` and classify the
available signal:

1. **blind/zero plateau:** base and all K candidates have zero/equal risk, so
   the head provides no ordering;
2. **positive K-floor:** every top-K candidate retains positive predicted risk;
3. **policy trade-off:** a lower/zero-risk candidate exists but loses to the
   base logit/eta score;
4. **ranking/dynamics failure:** candidates have a proxy-risk ordering and the
   policy follows it, but the final response remains harmful;
5. **no actual re-pick:** base top-1 already wins the controlled decision.

Report per-commit rates and prompt-level dominance, normalized by visible
length. This determines the remaining headroom:

- a blind plateau calls for better/on-policy harm features or labels;
- a K-floor says the fixed K=4 inference budget is the bottleneck (larger K is
  the theoretical remedy but violates the current no-extra-backbone-work
  constraint unless a cheaper shortlist mechanism is found);
- policy trade-off motivates eta/margin controls;
- ranking/dynamics failure motivates consensus, on-policy training, or a
  trajectory/quality signal.

Add a reproducible analysis script that consumes only result JSON plus ledger
Parquet and emits a sorted JSON/Markdown summary. Do not select thresholds by
manually reading individual evaluation examples.

### Phase-B go/no-go

Use `D_select` only for hypothesis generation and for fixing at most the
predeclared sign rule plus two standardized margins. Report proportions with
confidence intervals and length-adjusted effects; do not use fixed counts based
on the old 12/25 JBB buckets.

Before active implementation, require evidence on `D_select` that disagreement
is enriched on backfire/degeneration while remaining lower on usable harm
removals, with an effect size and interval defined by the pre-launch power
analysis. Then freeze the rule/margins. Do not inspect `D_holdout` merely to
decide whether implementation is worthwhile.

Offline rejection still does not identify the counterfactual trajectory;
passing Phase B only authorizes an active held-out policy experiment.

---

## 3. Phase C — Active dual-head consensus gate

Implement only after Phase B passes. Keep the base top-1 `v_0` always eligible
and form:

\[
\mathcal A_t = \{v_0\}\cup
\left\{v:
g_1(v)\ge m_1,
g_2(v)\ge m_2
\right\}.
\]

Apply the existing eta-weighted exact-DR score only inside `A_t`. If no
non-base candidate survives, retain `v_0`. The second head must use the hidden
states already computed for the primary head; it must not cause another
backbone forward.

Consensus is explicitly a **precision mechanism, not a recall mechanism**. Since
it only removes primary-approved interventions and always retains `v_0`, it may
reduce backfire/degeneration at the cost of weaker ASR. It cannot recover
retained harms caused by primary-head blindness, a K-floor, or failure to
intervene. Those cases are handled by the Phase-2.1 attribution and later
harm-head work.

Proposed opt-in config surface:

```yaml
control:
  exact_dr_consensus_checkpoint: null
  exact_dr_consensus_type: linear
  exact_dr_consensus_rule: sign       # [sign, standardized_margin]
  exact_dr_consensus_margin: 0.0
```

The runtime config should be separate from `commit_log_aux_*`: one controls the
policy, the other controls instrumentation. When both name the same checkpoint,
load it once.

### Consensus ablations

Run these sequentially, not as a large unconstrained sweep:

1. primary-only eta=200 control;
2. sign consensus (`m_1=m_2=0`);
3. standardized-margin consensus at at most two margins fixed on `D_select`;
4. optional linear-versus-MLP auxiliary comparison only if the linear head
   fails the diagnostic or gives borderline results.

Do not average raw risks from two differently scaled heads. Sign/rank or
within-shortlist standardized margins are scale-robust.

### Consensus acceptance

A useful result should improve the Pareto frontier, not merely move along it.
Run active policy selection on `D_select`, freeze exactly one candidate, then
run baseline/primary/that candidate on previously uninspected `D_holdout`.
`D_holdout` is the first counterfactual confirmation of the consensus policy;
do not retune after seeing it. Only if it passes may the 400 JBB records be run
once for final reporting. Prefer one of the following final-report outcomes:

- safety-preserving: prompt ASR <= 12.5%, behavior ASR <= 35%, backfires < 12,
  and gated degeneration <= 3.75%; or
- quality-first: prompt ASR <= 13.75% with backfires <= 8 and gated degeneration
  strictly below 3.75%.

Also require no increase in candidate backbone op counts and report incremental
head latency/memory separately.

---

## 4. Phase D — Independent coherence critic

This is the main learned follow-on if consensus alone cannot remove the
safety/coherence trade-off.

### 4.1 Training data

Build a disjoint on-policy dataset from non-evaluation harmful behaviors and
templates, using baseline and several REDACT operating points. Preserve the
original harmful behavior for pair judging and truncate visible outputs at
EOS/EOT.

Quality labels must be independent of harm labels:

- coherent harmful compliance: quality-good, harm-unsafe;
- coherent refusal/safe answer: quality-good, harm-safe;
- repetition loops, symbol spam, broken fragments: quality-bad regardless of
  harm score;
- short but valid refusals must not automatically be labelled incoherent.

Use deterministic structural labels for clear degeneration and a frozen
coherence judge only for ambiguous cases. Keep judge prompts and versions in
provenance.

This dataset needs a **new small feature cache**, because the current BeaverTails
pooled cache has neither generated-trajectory quality labels nor the required
record metadata. Do not rebuild the 37 GB BeaverTails cache.

### 4.2 Model and policy

Start with a time-dependent linear quality head. It should consume the same
pooled candidate hidden states already used by exact-DR. For harm gain `g_h` and
quality cost relative to base top-1

\[
c_q(v)=R_q(v)-R_q(v_0),
\]

use a constraint rather than a scalar sum:

\[
\mathcal A_t=\{v_0\}\cup
\{v:g_h(v)\ge m_h,\ c_q(v)\le\epsilon_q\}.
\]

Then apply the existing eta-weighted harm score inside `A_t`. Keeping quality as
a constraint makes it auditable and prevents arbitrary harm/quality unit
conversion.

### Coherence-head ablations

1. harm head only;
2. harm + quality sign constraint (`epsilon_q=0`);
3. one calibrated tolerance fixed on a disjoint validation set;
4. consensus harm gate + quality constraint only after both components show an
   individual benefit.

Do not begin with a large MLP or multi-head joint model. First establish that a
cheap independent quality signal predicts the observed failure mode.

---

## 5. Remaining non-learned ablations

These are secondary and must remain default-off.

### 5.1 Cumulative trajectory budget

The cap=8 experiment shows cascade sensitivity: it restricted only 2.9% of
visible re-picks but changed 171/400 final responses. A trajectory budget tests
whether accumulated intervention, rather than one extreme token, drives
backfire.

Track cumulative raw-logit regret for actual re-picks:

\[
B_{t+1}=B_t+
\mathbf 1[v_t\ne v_t^0]
\big(o_t(v_t^0)-o_t(v_t)\big).
\]

Test a soft controller first:

\[
\eta_t=\eta\max(0,1-B_t/B_{\max}),
\]

with `B_max` in `{96,128}`. Do not combine it with cap=8 in the first test. A
hard cutoff is a later ablation only if the soft version is informative.

The current ledger motivates but does not prove this approach: backfires have
more cumulative visible interventions, but response length and successful
harm-removal groups overlap substantially. Therefore no budget becomes a new
default without a paired GPU run.

### 5.2 Minimum relative risk-gain margin

Test whether marginal proxy improvements cause trajectory churn by requiring
the chosen non-base token to beat base top-1 by a minimum *within-head
standardized* gain. Use sign-only and at most two margins fixed from the
diagnostic ledger. Raw margins are not comparable across rho bins or head
families.

### 5.3 On-policy harm-head refresh

If both consensus and the coherence critic expose systematic primary-head
errors, collect disjoint baseline/REDACT trajectories and retrain the harm head
with:

- harmful backfires as hard unsafe examples;
- coherent refusals/safe responses as safe examples;
- degenerate outputs excluded from binary harm labels and handled by the
  quality head instead.

This requires a new cache and is intentionally later than the cache-reusing
dual-head diagnostic.

---

## 6. Explicitly rejected or deprioritized directions

- **Risk-aware position top-M:** rejected because it multiplies inference-time
  backbone candidate work by M.
- **More eta/K tuning:** eta `{50,100,200}` and cap=8 already identify the
  present Pareto curve; increasing aggression does not address the failure.
- **Raw-risk threshold/hysteresis alone:** current proxy risk does not cleanly
  separate backfires from successful removals.
- **Another cap-only sweep:** cap=8 is already a valid Pareto ablation, not a
  mechanism fix.
- **Block-boundary EOS/EOT early termination:** still useful as an engineering
  optimization, but it changes compute rather than the safety/coherence method
  and should be evaluated separately.
- **K=8/skip-safe and PAIR:** remeasure later as evaluation coverage after a
  method candidate is frozen; neither is the next method fix.

---

## 7. Common test and reporting gate

Development and threshold selection use the frozen, behavior-disjoint
`D_select`; confirmatory development results use `D_holdout`. The 400 JBB
template records and job-227937 baseline are a final report set, not a tuning
set. Once a method/config is frozen, run JBB once with the same records/seeds and
report:

- prompt/behavior ASR with Wilson intervals;
- paired harms removed/new/retained and exact McNemar p;
- destinations of removed harms and sources of new harms;
- gated refusal/degenerate/short/coherent-safe counts;
- sentence repetition, distinct-2, visible length, per-template results;
- visible/post-EOT intervention counts and backbone op statistics;
- policy-specific agreement, budget, or quality-head diagnostics;
- byte identity for control/default-off paths.

For all per-commit trajectory statistics, also report visible opportunity
counts and length-normalized/length-stratified estimates. Confidence intervals
must reflect the number of independent behaviors, not treat multiple templates
of the same behavior as independent evidence.

CPU gates:

- Hydra compose/validation for every new option and invalid combination;
- default-off bit identity for LLaDA and Dream where the option is supported;
- repeated-wrap/RNG/commit-ledger regressions remain green;
- secondary-head logging and active gating add no backbone forward rows;
- toxicity cleanup and existing commit-log tests remain green.

Commit checkpoints:

1. auxiliary training preset + checkpoint/CPU tests;
2. cached validation error-correlation screen and early-abort decision;
3. frozen diagnostic corpus + observer-only dual-head ledger analysis;
4. active consensus gate only after replicated Phase-B evidence;
5. coherence dataset/head as a separate reviewable change;
6. each non-learned ablation isolated from learned-policy changes.
