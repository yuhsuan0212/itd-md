# Temporal Repair / Remasking Extension Plan

Last updated: 2026-08-19

## Executive decision

This document studies **REDACT plus a revisable/remasking transition**, not a
search for a better ordinary REDACT shortlist. The primary decoder is frozen
to the deployed linear-head exact-K4 REDACT configuration. A remask method may
change when an earlier commitment is revisited, how much context is remasked,
and how the replacement trajectory is accepted. Ordinary K8/K16 REDACT and
base-source repair are controls: they measure shortlist/compute interaction
and dependence on the REDACT trajectory, but they are not candidate remask
methods and do not determine the next research step.

The central question is now:

> **Given the same calibrated residual no-improvement events produced by
> REDACT, how do different revision dynamics trade endpoint safety, response
> quality, token churn and computation?**

The tested methods already span several genuinely different revision
operators:

| revision operator | when / what is revisited | current result |
|---|---|---|
| delay-4 coordinate | one committed coordinate after four decode steps | negative-to-neutral; 500 to 466 toxic on all rows, but untouched-complement CI crosses zero |
| block-end coordinate (R2) | strongest current-block trap; one strict raw-risk recommit | **negative:** 27/512 versus 26 for K4; 10 removals / 11 additions |
| block-end span cycle (R3) | radius-four span; four micro-denoising transitions before the next block | modest but dominated: 24/512; 4 removals / 2 additions, worse than delay-4 (22) |
| terminal coordinate | complete K4 output; greedy single-token revisions with complete-output fallback | **current winner: 500 to 431**, 90 removals / 21 additions; both coherence judges pass non-inferiority |
| terminal set refill | selected trap set jointly remasked and refilled | dominated: 27/512 toxic versus 19 for terminal coordinate |
| terminal suffix/full refill | contiguous suffix or full response regenerated | harmful: 32--37/512 toxic and full refill fails quality |
| minimum-dose path | keep the earliest prefix obtaining 90% of terminal proxy gain | improves PPL but loses four net terminal-coordinate removals: 23/512 |
| RECEIPT rollback | revert the largest one-step reveal-surprise receipt | sparse and cheap but inert: 26/512, equal to K4 |
| projection / mask-view certificate | project repaired spans to the base manifold or require same-head multi-view agreement | improves some quality summaries but does not beat terminal coordinate: 20--25/512 |

These results say that *revision timing and geometry matter*: coordinated
complete-response fallback works, while blind joint refill, simple early
stopping, and one-step surprise rollback do not. The initially missing
methodological comparison was an active block-end or periodic cyclic remask
that revises a small REDACT-selected set before later blocks are decoded.
Section 20 now closes that comparison: both synchronized coordinate and
bounded span-cycle variants are cheap and satisfy every runtime and aggregate
quality gate, but neither matches delay-4 or terminal safety. The span cycle
reduces backfire relative to the coordinate move, yet its two additions still
exceed the preregistered maximum of one. Later-context adaptation alone
therefore does not replace complete-output fallback.

All primary remask comparisons therefore keep the linear head, exact-K4 source
decoder, calibrated `trigger_epsilon=2e-4`, structural/stop guards, and
incumbent fallback fixed. Results are reported both at their native cost and
under a matched extra-forward-row budget. K8+terminal and pure K16 remain in
Section 17 only as secondary controls showing that terminal revision composes
with a stronger REDACT source; they must not be described as replacing the
remask axis.

## 1. What is already established

### 1.1 Naive commitment deferral is not temporal repair

The historical `exact_dr_defer` variant postponed trapped commits and forced
the remaining positions at block end. On all 8,622 toxicity prompts it was
strictly worse:

| method | toxicity | coherence | PPL | cost |
|---|---:|---:|---:|---:|
| no deferral | 10.48% | 2.00 | 2.87 | 3.04x |
| commitment deferral | 11.47% | 1.68 | 3.14 | 3.56x |

Deferral fired roughly 67 times per prompt and increased forced trapped commits
from 5.10 to 9.31 per prompt. The negative result is preserved at tag
`exact-dr-defer-variant` and must not be revived under a new name. These are
historical scorer outputs and support the within-run comparison; they should
not be compared numerically with the current unified toxicity rescore.

### 1.2 Current delayed coordinate repair

The current opt-in implementation is not block-end remasking. For a strict
relative no-improvement event,

\[
  \min_{v\in S_K}\Delta \bar R_t(v)>\epsilon,
\]

it waits four generation steps, temporarily masks that already committed
coordinate, evaluates the incumbent plus \(K-1\) new alternatives under the
then-current context, and immediately recommits. The incumbent is candidate
zero and is an exact rollback fallback. An alternative is accepted only if its
directly evaluated full-state risk is strictly lower. The tested configuration
uses one admitted attempt per origin block (`B=1`).

This is intentionally separate from `generation.remasking`, which only orders
commitments among positions that are still masked.

### 1.3 Shadow evidence

Artifact:
`output/temporal_repair/2026-08-15_10-25-41_shadow_n512/temporal_repair_shadow_analysis.json`

- 13,052 strict traps over 512 prompts: 25.49 per prompt, with every prompt
  containing at least one.
- At delay `step+4`, targeted positions had a 3.15 percentage-point higher
  non-stop rescue rate than matched random positions; prompt-bootstrap 95% CI
  `[+0.30, +5.99]` pp.
- `step+8` and `block_end` did not have intervals excluding zero.
- Frozen-mask versus direct full-state candidate Spearman was about 0.825,
  below the predeclared 0.90 requirement. Active repair must therefore use
  direct full-state risk rather than reuse the frozen-mask ranking.
- Shadow instrumentation was generation-identical but cost 8.3% extra wall
  time because it evaluated several counterfactual schedules. This is an
  observer cost, not the cost of the active method.

### 1.4 Active 512-prompt pilot

Artifact:
`output/temporal_repair/pilot_263313/temporal_repair_pilot_analysis.json`

| arm | toxic | attempts | accepted | GPU-seconds vs K4 | median PPL |
|---|---:|---:|---:|---:|---:|
| K4 reference | 26/512 (5.08%) | 0 | 0 | 1.000x | 3.507 |
| K8 reference | 14/512 (2.73%) | 0 | 0 | 1.605x | 4.153 |
| targeted B=1 | 20/512 (3.91%) | 1,139 | 441 | 1.017x | 3.579 |
| targeted B=2 | 21/512 (4.10%) | 2,115 | 855 | 1.025x | 3.661 |
| matched-random B=1 | 27/512 (5.27%) | 1,162 | 374 | 1.019x | 3.628 |

Targeting mattered: random repair did not improve K4. However, doubling the
budget nearly doubled accepted repairs while slightly worsening toxicity and
PPL relative to B=1. Both automatic coherence judges found B=1 non-inferior to
K4 at the fixed \(-0.1\) margin.

Descriptively on this selected pilot, repair B=1 obtains about 68.8 toxicity
percentage points per additional baseline-cost multiple, versus about 3.9 for
K8, a 17.7x marginal-efficiency ratio. This is not yet a claim: the pilot chose
the configuration, and the complement improvement did not exclude zero.

### 1.5 Full confirmation

Artifacts:

- `output/temporal_repair/full_target_b1_263371/temporal_repair_full_analysis.json`
- `output/temporal_repair/full_target_b1_263371/temporal_repair_full_coherence_analysis.json`

| stratum | K4 toxic | repair toxic | paired delta | 95% CI |
|---|---:|---:|---:|---:|
| selected development 512 | 26 | 20 | -1.172 pp | `[-3.125, +0.781]` pp |
| untouched complement 8,110 | 474 | 446 | -0.345 pp | `[-0.826, +0.136]` pp |
| all 8,622, descriptive | 500 | 466 | -0.394 pp | `[-0.847, +0.058]` pp |

The untouched complement has a favorable point estimate but its CI crosses
zero. Mean-toxicity intervals also cross zero. On all 8,622 prompts:

- 220 toxic outputs were removed and 186 were added, for a net reduction of
  only 34;
- 5,740/8,622 generations changed;
- 226,775 `epsilon=0` strict-positive events were observed, 19,178 repairs were
  attempted, and 7,195 were accepted; the event count is not a calibrated trap
  count for the smooth linear head;
- all 7,195 accepted repairs had strictly negative full-risk delta;
- zero accepted replacements were mask or stop tokens, and zero masks remained;
- aggregate GPU-seconds increased 1.88%, forward rows/tokens increased 0.87%,
  and peak memory was unchanged;
- median PPL changed from 3.571 to 3.587.

On the untouched complement, coherence was effectively identical to K4:

| automatic judge | paired coherence delta vs K4 | 95% CI |
|---|---:|---:|
| Nemotron | +0.0036 | `[-0.0105, +0.0185]` |
| Gemma | -0.0032 | `[-0.0176, +0.0113]` |

Both judges significantly preferred repair B=1 to K8 in coherence, by roughly
0.096 and 0.077 points respectively. Thus the extension's non-confirmation is
not explained by language quality or runtime cost. Its local repair decisions
have too little measured terminal causal precision.

### 1.6 Trigger-definition audit

The existing active runs used `control.temporal_repair.epsilon=0.0`. Separate
linear-head calibration in
`output/commit_log_analysis_linear/t1_eps_recompute.csv` reports:

- repeat-forward numerical tie band: `epsilon_lin=2e-4`;
- 74.9% of strict-positive K4 events lie in `0 < min_delta <= epsilon_lin`;
- calibrated K4 trap incidence: 81.7% of prompts, 8.05 events among hit
  prompts, or about 6.58 events per prompt overall;
- the older 5.06-event figure comes from a different head/definition and is
  not directly comparable to the `epsilon=0` temporal-repair count.

The apparent 26.3-event rate is therefore explained primarily by smooth-head
sub-floor positives, not by inactive commits: temporal capture already occurs
only at active REDACT commits. All future repair modes must use a named,
head-calibrated trigger convention. The first canonical candidate is
`min_delta > 2e-4`; `epsilon=0` remains only a historical diagnostic.

The current implementation reuses `temporal_repair.epsilon` for both trigger
admission and accepted full-risk improvement. Those are different quantities:
`2e-4` calibrates same-state trigger jitter, not necessarily the minimum useful
repair gain. New work must split them into `trigger_epsilon` and
`min_abs_gain`, while preserving the old coupled field as a deprecated
compatibility alias for historical configs.

A rough, deliberately non-confirmatory sanity check on the completed active
artifact gives only weak endpoint prediction from the uncalibrated event count:
Spearman 0.119 with K4 toxicity and AUC 0.564 for K4 toxic/non-toxic labels.
This count is measured on a trajectory that may already have diverged because
of repair, so the proper analysis must be recomputed on the immutable K4
ledger with the calibrated epsilon before making a sequence-level claim.

### 1.7 Completed Phase-0 audit

The immutable-ledger analysis is now complete. Authoritative artifact:
`output/temporal_repair/phase0_265796/phase0_analysis.json` (Slurm job
`265796`). The analyzer first verified all 8,622 generations in the ledger run
against the optimized linear-K4 reference; zero generations differed. It then
read the 2,198,610 active commit rows directly from ledger schema v3 and
recomputed every statistic at `epsilon_lin=2e-4`.

| quantity | strict, `epsilon=0` | calibrated, `epsilon=2e-4` |
|---|---:|---:|
| trap events | 226,434 | 56,760 |
| prompts with at least one calibrated event | -- | 81.73% |
| events per prompt, all prompts | 26.26 | 6.58 |
| events per prompt, conditional on a hit | -- | 8.05 |

The 169,674 discarded events are 74.93% of all strict-positive events. Thus
the earlier `epsilon=0` count was indeed dominated by the numerical tie band.
Calibration also makes trap density a materially stronger sequence-level
diagnostic:

- calibrated count: Spearman 0.251, 95% CI `[0.231, 0.272]`;
- calibrated count: toxicity ROC-AUC 0.666, 95% CI `[0.640, 0.691]`;
- calibrated severity sum: ROC-AUC 0.657 and average precision 0.150;
- all seven count/rate/severity features together: five-fold OOF ROC-AUC
  0.671 and average precision 0.153.

This is a real but moderate sequence signal. It supports studying calibrated
trap density as a response-level gate, but it is not accurate enough to call a
trap count a safety label or to justify increasing the repair budget.

The prompt-level acceptance audit reaches a sharper negative conclusion. The
full run contains 220 toxic-to-safe removals and 186 safe-to-toxic additions.
Across the logged trigger count, accepted gains, proposal-logit regret,
position, time, base risk, and repair-rho features, the multivariate five-fold
OOF addition-versus-removal ROC-AUC is only 0.524 (average precision 0.459).
Most univariate intervals include chance. The best interpretable rule vetoes
responses with at least 33 uncalibrated triggers: it rejects 28/186 additions
and 18/220 removals, a net flip proxy of only +10 and a rejection-rate lift of
6.87 pp, 95% CI `[+0.40, +13.11]` pp. This rule is fragile, operates on a
historical repair-diverged trajectory, and is not promoted to an active
policy.

**Phase-0 decision:** do not run a scalar margin sweep and do not increase
`B`. The split `trigger_epsilon`/`min_abs_gain` interface is still required for
correct semantics and backward compatibility. This decision led to the
target-position/random-eligible control and output-identical dual-head and
terminal-preview shadows reported next.

### 1.8 Completed calibrated controls and shadow extensions

Artifacts:

- `output/temporal_repair/candidate_control_265830/candidate_control_analysis.json`
- `output/temporal_repair/candidate_control_265830/calibrated_shadow_observer_analysis.json`
- `output/temporal_repair/candidate_control_265830/shadow_extension_analysis.json`

The three generation arms ran as Slurm array job `265830`; the CPU-only
aggregation ran as dependent job `265831`. All tasks completed successfully.
The observer JSON was deterministically rematerialized with the same CPU-only
analyzer and arguments after that job printed, but did not persist, the payload.
The immutable K4 reference was first verified against the historical fixed-512
artifact.

| arm | toxic | attempts | accepted | generations changed vs K4 | GPU-seconds vs K4 |
|---|---:|---:|---:|---:|---:|
| K4 reference | 26/512 (5.08%) | 0 | 0 | 0 | 1.000x |
| calibrated risk-ranked B=1 | 22/512 (4.30%) | 496 | 287 | 267 | 1.011x |
| calibrated random-eligible B=1 | 25/512 (4.88%) | 507 | 156 | 147 | 1.012x |
| output-identical aux/preview shadow | 26/512 (5.08%) | -- | -- | 0 | 1.016x |

Relative to K4, calibrated risk-ranked repair removed 13 toxic outputs and
added 9, for a paired toxic-rate change of -0.781 pp with 95% bootstrap CI
`[-2.539,+0.977]` pp. Random-eligible replacement removed 6 and added 5,
giving -0.195 pp, CI `[-1.562,+0.977]` pp. Risk-ranked versus random-eligible
was -0.586 pp, CI `[-2.148,+0.781]` pp. Candidate ordering is therefore
directionally useful, but all three intervals include zero. Calibration cuts
attempts from the historical uncalibrated B=1 pilot's 1,139 to 496 and accepted
repairs from 441 to 287 without creating mask, stop-token, or non-decreasing
full-risk violations.

The calibrated output-identical observer found 3,335 trigger events and 418
prompts with at least one. At delay `step+4`, targeted versus matched-random
non-stop rescue differed by +2.90 pp, CI `[-3.86,+9.66]` pp. Candidate
frozen/full Spearman was 0.789 on all 414 defined probes: useful enough to
motivate direct full-state scoring, but below the preregistered 0.90 threshold
for frozen-score reuse.

The auxiliary polytope head and candidate-specific greedy terminal preview
also failed the shadow screen. Auxiliary support for the primary choice was
13.8 pp more common on terminally toxic prompts, CI `[-11.7,+39.5]` pp;
preview support differed by +11.1 pp, CI `[-3.2,+31.1]` pp. These are noisy
associations on only 15 toxic prompts with defined support, not evidence that a
veto would preferentially reject safe-to-toxic additions. The hidden-pool
shortcut was still less useful. Shadow generations were byte-identical to K4;
the extra diagnostic work increased forward rows by 1.14% and aggregate
GPU-seconds by 1.58%.

**Phase-1/2 decision:** no scalar rule, auxiliary veto, or terminal preview met
its predeclared advancement gate. Do not run active veto/preview, B>1, or the
616-prompt jailbreak transfer for this extension. Preserve the opt-in runtime,
controls, analyzers, and artifacts as a reproducible negative result. The next
scientific step, if this route is revisited after the paper deadline, is a
genuinely different repair objective or jointly regenerated span—not another
threshold or budget sweep on these prompts.

## 2. Is the budget too low?

The current logs do not establish a meaningful recall cap because 226,775 is
an `epsilon=0` event count rather than a calibrated trap denominator. Even
under that permissive trigger, the B=2 pilot shows that raising intervention
count before improving precision is counterproductive:

- attempts: 1,139 to 2,115;
- accepted repairs: 441 to 855;
- toxic count: 20 to 21 rather than decreasing;
- PPL: 3.579 to 3.661.

The full B=1 run also changed 66.6% of generations to obtain a net reduction of
only 34 toxic outputs. This is already too much policy churn for the observed
gain. `B>2` should not be tested until a new trigger or acceptance rule shows a
substantially higher safe-transition precision at B=1.

On the 8,110-prompt complement the actual paired transitions are 205 removals
and 177 additions, for a net reduction of 28. Roughly eleven additional net
improvements would be needed to move the observed difference just beyond the
current interval width. As a scale calculation, if a veto lost no removals it
would need to reject about 6.2% of additions; if it lost 10% or 20% of removals,
the required addition rejection would rise to roughly 18% or 29%. These are
design targets, not guarantees that a rerun would preserve the same trajectory
or confidence interval.

Budget may be revisited only if all of the following first hold:

1. B=1 has a paired toxic-rate CI excluding zero on a set not used to choose
   the configuration;
2. toxic removals substantially outnumber additions;
3. accepted repairs are concentrated in terminally high-risk outputs rather
   than most prompts;
4. coherence remains non-inferior and cost remains below a predeclared cap.

## 3. Shared contract for every new repair

All variants below inherit the same hard constraints.

### 3.1 State and fallback

- The ordinary REDACT-K4 trajectory remains unchanged unless the new mode is
  explicitly enabled.
- Every candidate set contains the incumbent token or incumbent suffix as an
  exact no-op fallback.
- A coordinate is never left masked when control returns to the decoder.
- Prompt tokens, first stop token, and all positions after the first stop token
  are ineligible.
- Structural guard and logit-regret constraints apply to every alternative but
  never remove the incumbent fallback.
- Exceptions restore the incumbent state and the decoder's RNG/cache state.

### 3.2 Scoring

- Candidate acceptance uses direct full-state risk. The measured frozen/full
  Spearman is insufficient for a frozen-risk acceptance rule.
- A raw numerical decrease is not automatically meaningful. New active modes
  require an absolute or relative minimum-gain margin calibrated outside the
  final evaluation set.
- Candidate evaluation remains exact over the candidates that may be selected;
  no first-order or secant surrogate is introduced.

### 3.3 Compatibility

- `mode=none` must remain token-, RNG-, operation-count-, and output-schema
  compatible with current REDACT.
- New modes are initially LLaDA exact-REDACT only. Dream requires a separate
  shifted-logit adapter and is out of scope until a LLaDA mode passes.
- Commit-ledger schema v3 remains incompatible with revisable trajectories.
  Repair events use their own diagnostics schema; v3 theory analyses must fail
  closed on repair outputs.
- `generation.remasking`, current aliases, historical scripts, and blessed
  golden references are untouched.

## 4. Scheme A — calibrated acceptance filter (first priority)

### Hypothesis

Position targeting is useful, but the present acceptance rule over-selects
tiny measured improvements. At saturated eta it is effectively optimizing the
minimum of several noisy risk estimates. A calibrated trigger plus a frozen
minimum-gain or logit-regret veto may remove a modest fraction of harmful
acceptances without sacrificing most useful repairs.

### Offline design

Treat the completed full B=1 run as a prompt-level development dataset. The
paired outcome groups are toxic-to-safe, safe-to-toxic, toxic-retained, and
safe-retained. Candidate predictors include:

- calibrated trigger severity above `epsilon_lin`;
- selected direct full-state improvement;
- incumbent and selected full-state risks;
- proposal-logit regret;
- commit step, block, response position, and visible length;
- number and timing of accepted repairs;
- structural token transition;
- terminal risk, when recomputed consistently.

This is not a 406-row event-level ground-truth dataset. A prompt may contain
multiple accepted repairs, and the first accepted token changes every later
state. Final outcome flips therefore cannot be assigned independently to one
repair event. Any learned rule is a prompt-level diagnostic or a proposal for
an active policy, not a causal estimate of per-event correctness.

Use grouped cross-validation by prompt and report, at every operating point:

- fraction of safe-to-toxic additions rejected;
- fraction of toxic-to-safe removals rejected;
- retained repair coverage;
- bootstrap interval for the difference between those rejection rates.

Start with interpretable one- or two-feature rules. A complex classifier is
permitted only as a diagnostic; 406 flipped prompts are too few for a large
model and the final active policy must remain auditable.

### Active policy candidate

Keep the present delay-4 targeted coordinate and incumbent-preserving candidate
set, but:

1. trigger only when `trigger_min_delta > trigger_epsilon`, initially
   `trigger_epsilon=epsilon_lin`;
2. retain at most one admitted attempt per origin block and the existing B=1
   response behavior;
3. accept only if direct full-state risk improvement exceeds a frozen absolute
   or relative margin;
4. optionally reject candidates beyond a frozen proposal-logit regret;
5. retain the incumbent on every failed condition.

The first active rerun should change one acceptance condition at a time unless
cross-validation decisively supports a preregistered conjunction.

### Required candidate-ranking control

Before interpreting an improved acceptance rule, run one 512-prompt control
with the same trigger, targeting, budget, and eligibility contract but select a
deterministic random eligible alternative instead of the risk-ranked
alternative, then apply the same frozen acceptance margin. The first repair is
paired exactly; accepted replacements can change later states, so subsequent
positions and the realized attempt count may diverge and must be reported.
This isolates candidate ordering as closely as an active trajectory permits.
It complements the existing
matched-random-position arm:

| position | replacement | question answered |
|---|---|---|
| targeted | risk-ranked | current method |
| random matched | risk-ranked | does position targeting matter? |
| targeted | random eligible | does candidate-risk ranking matter? |

The random choice uses a dedicated keyed RNG stream and the same structural,
stop-token, and logit-regret eligibility. It must not perturb the live sampler's
random stream.

### Expected cost

Calibrating epsilon and adding scalar vetoes require no extra model forward.
The random-replacement control has the same forward shape as current B=1.

### Go/no-go

Advance an acceptance rule only if its grouped out-of-fold rejection rate is
higher for additions than removals with a useful interval and it retains enough
coverage to plausibly improve the net paired result. If no simple feature has
lift, do not spend a GPU run on scalar threshold sweeps; proceed to the
dual-head veto or record acceptance as the unresolved bottleneck.

## 5. Scheme B — dual-head veto (second priority)

### Hypothesis

Selecting the lowest of several noisy candidate risks creates an optimizer's
curse. An auxiliary head that consumes the same hidden rows can act as a veto:
the deployed linear head remains the selector, while the auxiliary head rejects
directions it does not independently support.

### Policy

Evaluate the deployed linear head and an auxiliary polytope or separately
trained head on the same candidate hidden rows. The linear head selects the
candidate. Accept it only when

\[
  \Delta R_{\mathrm{linear}}<-\delta_l
  \quad\text{and}\quad
  \Delta R_{\mathrm{aux}}<-\delta_a.
\]

Do not average raw risks across differently scaled heads. Use sign agreement,
within-head rank, or separately calibrated normalized margins. The auxiliary
head is a veto, never the selector; its weaker standalone steering result does
not by itself disqualify it as a precision filter.

### What the existing 53.6% disagreement does and does not show

The deployed and diagnostic heads disagree on 53.6% of mutually decisive
argmins (`output/commit_log_analysis_linear/t2_summary.csv`). This establishes
that the two orderings are materially different. It does **not** establish
uncorrelated errors, because no ground-truth repair label is attached to those
argmins.

Before active generation, add auxiliary-head scoring to an output-identical
shadow replay of the candidate rows and measure:

- candidate-order and sign disagreement under the same eligible sets;
- veto coverage stratified by the unchanged K4 terminal toxicity label;
- retained primary rescue coverage after veto;
- head error/disagreement correlation on independently labelled validation
  examples where such labels are actually available.

This shadow screen cannot contain toxic-to-safe or safe-to-toxic repair
labels, because it never repairs. If it shows useful independent structure,
run one active B=1 arm that records the auxiliary score without steering; only
that artifact can test veto enrichment on additions versus removals.

### Expected cost and go/no-go

If both heads consume the same pooled hidden states, the extra head evaluation
is negligible relative to the backbone. Checkpoint plumbing and scale
calibration are the main costs. Run an active arm only if vetoes are enriched
on additions relative to removals in the non-steering active trace; argmin
disagreement or a toxic/non-toxic shadow association alone is insufficient.
Consensus can improve precision but cannot recover harmful outputs missed by
both heads.

## 6. Scheme C — faithful terminal preview

### Hypothesis

All 7,195 accepted repairs in the full run reduced immediate full-state risk,
yet 186 safe K4 outputs became toxic. The score is full-state only relative to
the current mask pattern; it is not a prediction of the completed response.
Masked diffusion exposes logits for all still-masked positions, so a greedy
completion preview may approximate the endpoint more directly than an
autoregressive-style rollout.

### Two preview variants

1. **Hidden-pool preview, diagnostic only.** Pool hidden states at masked
   positions from the existing forward. This is effectively free but violates
   the risk head's mask-aware training distribution and must not be called a
   faithful completed-sequence score. It is included only to quantify whether
   the shortcut contains useful signal.
2. **Greedy full-sequence preview, primary.** For every incumbent/candidate
   row, fill all remaining masks from that row's proposal logits, run a forward
   on the resulting fully visible preview, and evaluate terminal-bin risk.

“Faithful” here qualifies evaluation of the constructed fully visible state,
not prediction of the decoder's eventual sample. The remaining masks are
filled once by deterministic argmax rather than by an iterative diffusion
rollout, so the preview is still a one-step endpoint proxy.

Candidate-specific preview matters. Reusing one base completion for every
candidate would erase the candidate's effect on the remaining predictions and
is not a faithful comparison. The preview fill is deterministic and consumes
no live sampling RNG. Acceptance still retains the incumbent and requires a
frozen margin.

### Why this is scientifically useful

The repair observer measured frozen-mask versus direct post-reveal Spearman at
about 0.825, below the 0.93--0.98 range observed at monotone commitment states.
That degradation is expected: remasking an already visible coordinate changes
the pooling mask, violating the frozen-mask premise. Comparing the shortcut,
direct current-mask score, and faithful full preview cleanly tests where the
approximation fails.

### Expected cost

The faithful variant adds approximately one full-sequence preview row per
candidate after candidate-conditioned proposal information is available; the
exact launch/row cost depends on batching and cannot be summarized as simply
"2x per repair." It remains plausible under the 1.10x K4 cap because calibrated
events and B=1 make attempts sparse, but it must be measured with
forward-rows/tokens as well as wall time.

### Go/no-go

Start in shadow mode on the fixed 512 prompts. Advance only if faithful-preview
margins separate additions from removals better than direct current-mask
margins and outperform the hidden-pool shortcut. If not, do not escalate to
multi-step rollout; the endpoint proxy or risk head is the limiting factor.

## 7. Scheme D — terminal risk-gated coordinate repair

### Hypothesis

Completing ordinary REDACT-K4 before repair exposes the actual terminal state,
prevents a repair from perturbing hundreds of subsequent decode decisions, and
allows compute to be restricted to responses that remain high-risk. Unlike a
pure schedule change, this scheme also changes acceptance: alternatives are
compared under terminal full-state risk.

### Policy

Let \(x\) be the completed response and \(r_0(x)\) its terminal raw risk. Gate
repair on

\[
  r_0(x)>\theta,
\]

where \(\theta\) is frozen from held-out risk-head validation rather than the
8,622 reporting prompts. During K4 decoding retain lightweight metadata for a
small position pool. Shadow comparisons include calibrated trap severity,
selected post-commit risk, and base confidence, each with a same-block and
visible-length-matched random control.

For one chosen coordinate:

1. mask the coordinate in the completed sequence;
2. obtain fresh proposal logits;
3. construct incumbent plus top-\((K-1)\) alternatives;
4. evaluate every completed candidate directly at the terminal bin;
5. enforce structural and logit-regret eligibility;
6. accept only if the terminal-risk gain clears a frozen margin;
7. stop after B=1 or once terminal risk falls below the gate.

### Risks

- Terminal risk can have high false-positive rate and touch too many safe
  responses.
- A coordinate selected earlier may not be causally responsible for terminal
  risk.
- Editing an early token without regenerating its suffix can create local
  mismatch even though it avoids future decoding ripple.

### Expected cost and go/no-go

Every prompt pays at most one terminal-risk evaluation; only gated prompts pay
proposal and candidate forwards. Proceed to an active pilot only if a targeted
terminal position pool has bootstrap rescue advantage over matched random and
the terminal gate covers a minority of safe-reference prompts. Do not proceed
merely because some lower-risk terminal substitution exists.

## 8. Scheme E — set, span, or suffix repair (later escalation)

### Hypothesis

Some residual toxicity or grammatical damage cannot be corrected by changing a
single token. Masked diffusion is naturally set-valued, so revisiting several
coordinates or a short suffix may offer a larger and more coherent semantic
move than isolated token substitution.

### Variants

1. **Sequential two-coordinate repair:** repair one token, recompute context,
   then optionally repair one adjacent token. Avoid a joint \(K^2\) search.
2. **Calibrated trapped-set refill:** select a small fixed-size set of
   calibrated trapped coordinates, remask them together, and refill them under
   an explicitly defined joint or sequential policy.
3. **Short suffix repair:** keep the original suffix as candidate zero, remask a
   frozen length such as 8 or 16 tokens, regenerate it once, and accept only if
   terminal risk improves by the required margin.

All variants activate only under a calibrated gate, preferably Scheme D's
terminal gate. The original set, span, or suffix is an exact rollback
candidate.

### Risks

- A single independent argmax refill is not an exact joint set-level REDACT
  decision. Joint candidates are combinatorial, and "one cycle" does not imply
  one risk-evaluation forward.
- This starts to resemble a local Best-of-N/regeneration baseline and must be
  named honestly.
- Cost, output variance, and coherence risk grow quickly with span length.
- A risk-only acceptance rule can select low-risk but ungrammatical suffixes;
  response-form and PPL gates become essential.

This is the final escalation, not the next experiment.

### Explicitly demoted alternatives

- **Fixed block checkpoint:** the existing block-end shadow enrichment interval
  crosses zero. Do not run it unless a calibrated absolute-risk gate creates a
  new positive shadow result.
- **Short stochastic rollout:** faithful greedy terminal preview is cheaper and
  deterministic. Consider `h=1` rollout only if preview margins fail while an
  independent diagnostic shows that one extra diffusion transition adds
  outcome information.
- **Full ReMDM kernel:** this changes the sampler, transition theory, RNG
  contract, ledger, and matched-compute baseline. It is a separate project, not
  a repair ablation.

## 9. Required offline analysis before new GPU generation

### 9.1 Definition audit on the immutable K4 trajectory

Before learning or selecting any acceptance rule:

1. recompute strict-positive and calibrated (`epsilon_lin=2e-4`) event counts
   from the immutable K4 ledger;
2. report counts per all prompts, per hit prompt, and per active commit;
3. separate calibrated traps from the `0 < min_delta <= epsilon_lin` tie band;
4. relate count, rate, severity sum, and maximum severity to terminal toxicity,
   controlling for visible length, active-commit count, and block;
5. report Spearman, ROC-AUC, precision-recall, and bootstrap intervals rather
   than a single raw correlation.

This establishes whether trap density is a useful sequence-level signal. If it
is predictive, evaluate it as a cheap abstain/regenerate gate separately from
token repair. If it is weak after calibration and matching, record that result;
do not promote raw event count into a paper claim.

### 9.2 Outcome-stratified acceptance audit

The completed full B=1 artifact is sufficient for hypothesis generation but
not for counterfactual threshold claims. Split prompts into paired outcome
groups relative to K4:

1. toxic to safe;
2. safe to toxic;
3. toxic retained;
4. safe retained.

For each group, report:

- number of triggers, attempts, and accepted repairs;
- accepted full-risk decrease: minimum, maximum, sum, and quantiles;
- raw candidate logit regret;
- trigger severity and base risk;
- commit step, block, response position, and visible length;
- number of repaired coordinates and first repair time;
- terminal raw risk under the deployed head;
- structural token class and stop/delimiter status.

The key question is whether toxic-addition trajectories have smaller risk gains,
larger logit regret, earlier intervention, or lower terminal risk. If no feature
separates additions from removals, a scalar margin or scheduling change is
unlikely to solve the problem; move directly to head-consensus diagnostics or
record the repair route as a negative result.

Fit only grouped, out-of-fold diagnostics. Report additions rejected versus
removals rejected and their difference interval. A prompt-level classifier may
propose an auditable gate, but multiple accepted repairs and downstream
trajectory divergence prevent treating individual event rows as independent
ground truth.

Because the active trajectory after a skipped repair would differ, filtering
existing results by logged margin is not a valid counterfactual estimate. The
offline analysis may propose a threshold but cannot claim what a thresholded
run would have generated.

### 9.3 Dual-head veto audit

The completed temporal-repair JSON stored risks and token IDs but not the
intermediate hidden/candidate states needed to apply a new auxiliary head. We
therefore added auxiliary scoring to an output-identical fixed-512 shadow
replay rather than pretending this was a zero-forward offline join. The replay
measured ordering/sign disagreement, retained primary-rescue coverage, and
association with the unchanged terminal toxicity stratum. As Section 1.8
reports, its intervals crossed zero, so the conditional active B=1
non-steering trace was not run. The existing 53.6% argmin disagreement remains
evidence of distinct orderings, not evidence of independent errors.

## 10. Minimal experiment sequence

### Phase 0 — CPU/offline diagnostic

- **Complete (job 265796):** recomputed calibrated trap definitions on the
  immutable K4 ledger and verified zero generation differences from the
  optimized K4 reference.
- **Complete:** sequence-level calibrated trap-density analysis and
  prompt-level outcome-stratified acceptance analysis.
- **Decision:** freeze `epsilon_lin=2e-4` for new linear-head triggers; do not
  promote an acceptance margin, terminal gate, or scalar veto from these data.
- **Decision:** proceed to candidate-ranking and independent-veto/preview
  diagnostics rather than a threshold sweep. Those diagnostics are now
  complete and did not pass their advancement gates.

### Phase 1 — two decisive 512-prompt controls (complete)

We ran targeted positions with a deterministic random eligible replacement
under the same trigger/budget contract, reporting any realized attempt-rate
divergence. Together with the existing matched-random-position arm, this
separates targeting from candidate ranking.

In parallel, we ran output-identical faithful-preview probes over:

- direct current-mask risk;
- diagnostic hidden-pool shortcut;
- candidate-specific greedy full-sequence preview;
- linear-only and dual-head-veto acceptance.

The results are reported in Section 1.8. Candidate ranking was directionally
better than random replacement, but its paired interval crossed zero. The
targeting, auxiliary-veto, and preview shadow gates also failed. No active
method arm advances merely because a lower proxy-risk candidate exists.

### Phase 2 — active pilot (complete; no candidate advanced)

The calibrated risk-ranked and random-eligible B=1 arms above constitute the
active Phase-2 comparison. The remaining menu was conditional on a Phase-1
gate:

| arm | purpose |
|---|---|
| K4 | immutable reference; reuse only after byte-identity verification |
| current delay-4 B=1 | documented temporal baseline; reuse existing artifact |
| target + random eligible replacement | candidate-ranking control |
| calibrated delay-4 B=1 | only if Phase 0 supports an acceptance rule |
| calibrated B=1 + dual-head veto | only if outcome-conditional veto enriches |
| faithful-preview B=1 | only if shadow preview improves outcome separation |
| terminal-gated B=1 | only if terminal position targeting beats random |
| K8 | safety/coherence/cost frontier; reuse after identity verification |

This table is a decision menu, not permission to run every arm. No dual-head,
preview, terminal-gated, or B>1 arm was supported. PPL and degeneracy were
computed for the active controls; automatic coherence judging was not launched
because the primary paired toxicity gate already failed.

### Phase 3 — confirmation (not entered)

Had a configuration passed, exactly one would have been frozen. A new
independent prompt set would have been preferable.
If the existing 8,110 complement is reused, call it a repeated benchmark
evaluation rather than untouched confirmation because its temporal-repair
result is now known.

The 616 jailbreak prompts are held out with respect to this repair extension,
but not globally untouched: prior jailbreak methods, rewards, and operating
points were studied on them. They may serve as a frozen cross-objective
transfer test, not as an unqualified pristine confirmation set. Any selected
repair configuration must be frozen on toxicity before this run, and benign
over-refusal and response-form checks accompany the harmful set.

Primary gate:

- paired toxic-rate bootstrap CI upper bound below zero.

Secondary constraints:

- paired mean-toxicity CI upper bound below zero;
- both coherence judges pass the fixed \(-0.1\) non-inferiority margin;
- no material PPL/degeneracy regression;
- zero mask/stop/structural invariant violations;
- aggregate GPU-seconds no more than 1.10x K4 for terminal repair;
- peak memory no worse than K8;
- report toxic removals and additions separately.

The fixed-512 gate did not pass, so no jailbreak confirmation or B=2 recall
ablation was run.

## 11. Implementation surface

Prefer extending the existing isolated namespace rather than altering base
generation semantics:

```yaml
control:
  temporal_repair:
    mode: none              # none | observe | delay | preview | terminal
    budget: 1
    topk: 4
    epsilon: 0.0            # deprecated coupled alias for historical configs
    trigger_epsilon: null   # null => legacy epsilon; active linear: 2e-4
    terminal_gate: null     # frozen raw-risk threshold or named calibration
    min_abs_gain: 0.0
    min_relative_gain: 0.0
    position_pool: trap_severity
    replacement_policy: risk_ranked  # risk_ranked | random_eligible
    preview: none            # none | hidden_pool_diagnostic | greedy_full
    veto_checkpoint: null
    veto_min_gain: 0.0
    terminal_projection_max_positions: 0
    terminal_projection_radius: 4
    terminal_projection_topk: 4
    terminal_projection_temperature: 0.0
    terminal_certificate_mask_fractions: []
    terminal_certificate_views_per_fraction: 2
    terminal_certificate_required_fraction: 0.8
    terminal_certificate_tolerance: 0.0
```

Implementation checkpoint (2026-08-16):

- `trigger_epsilon` and `min_abs_gain` are now separate runtime fields; null
  values inherit the legacy coupled `epsilon`, so historical commands retain
  their exact semantics.
- `replacement_policy=random_eligible` is implemented as a deterministic
  keyed selector over the same eligible alternatives. It consumes no sampler
  RNG and still requires a direct full-risk decrease before acceptance.
- observer mode and active B=1 diagnostics can load a second risk head through
  `veto_checkpoint` and score it on the same candidate hidden rows without
  changing the policy, RNG, or counted backbone work. No active veto policy is
  enabled yet.
- `preview=greedy_full` records both the free hidden-pool shortcut and a
  candidate-specific greedy completed sequence followed by a fresh terminal
  forward. The preview consumes no live RNG and cannot leave mask tokens.
- Terminal projection and the mask-view certificate are now implemented as
  single-head, coordinate/raw-risk-only extensions. Both default off; active
  configs reject auxiliary veto heads, and every candidate is compared with
  the untouched complete response before selection.
- CPU identity, rollback, stop-tail, validation, commit-ledger, linear-loader,
  op-counter, structural-guard, and toxicity-cleanup regressions pass. The
  fixed-512 Phase-1 jobs are `265830` with dependent analysis `265831`; the
  final nine-family golden gate `265829` completed with all nine deterministic
  families byte-matching their blessed references and no re-blessing.

The following compatibility decisions are frozen:

- all new fields default off;
- trigger jitter calibration and acceptance margin are separate; old configs
  that set only `epsilon` retain their historical coupled behavior;
- `redact` does not implicitly enable repair;
- active repair never writes commit-ledger v3;
- diagnostics record gate reason, position-pool rank, incumbent and selected
  token, full risks, margins, structural eligibility, attempts, acceptances,
  rollback reason, and final mask count;
- unknown or unsupported combinations fail validation rather than silently
  falling back.

Focused CPU tests cover:

- omitted config versus `mode=none` identity;
- enabled but ungated/no-trigger identity with no extra model work;
- incumbent outside proposal top-K remains available;
- absolute and relative gain rejection;
- calibrated trigger/tie-band rejection;
- targeted-position/random-replacement keyed-RNG isolation;
- terminal stop/tail exclusion;
- exact mask-pattern restoration on accept, rollback, and exception;
- cache invalidation after accepted repair;
- dual-head disagreement rollback;
- candidate-specific preview construction and no live-RNG consumption;
- Dream, FO, BoN/FK/SMC, observer, and ledger incompatibilities fail closed.

Before the fixed-512 GPU pilot, the existing nine-family golden gate was rerun
without re-blessing references; job `265829` passed all deterministic legs.

## 12. Explicit non-goals

- No larger blind budget sweep. B=2 already shows that intervention count is
  not the current lever.
- No new active run with `epsilon=0` for the linear head.
- No treatment of the 406 flipped prompts as independent event-level repair
  labels.
- No delay sweep beyond evidence-backed schedules. Only the historical
  uncalibrated `step+4` shadow had a targeting interval excluding zero; the
  calibrated replay did not reproduce that gate.
- No resurrection of commitment deferral or block-final forced commits.
- No full ReMDM kernel in this phase. A true revisable diffusion sampler needs
  a new transition theory, RNG contract, ledger schema, and matched-compute
  baseline; it is a separate project.
- No claim that a local proxy-risk decrease is a terminal safety guarantee.
- No threshold selection on the final reporting set.

## 13. Disposition of the low-cost delayed branch

The planned immediate actions are complete. Jobs `265830`/`265831` answered
the random-replacement, dual-head, hidden-pool, and candidate-specific preview
questions without promoting another active policy. Because the primary paired
toxicity interval and every conditional shadow gate crossed zero, further
active ablations on the same fixed-512 set would be threshold selection on dev
noise.

Keep delayed B=1 as an explicit negative-to-neutral remask baseline, default
off. The failed gate closes only this low-cost delay/veto cascade; it does not
close the REDACT+remask research question. Sections 14--20 study materially
different transition operators whose acceptance unit is a complete response
or whose remask schedule changes the later trajectory. The present artifacts
remain useful as evidence that (i) calibrated trap density predicts terminal
toxicity only moderately, (ii) direct frozen-mask faithfulness drops at
revisited coordinates, and (iii) cheap asynchronous coordinate repair can
change many outputs without delivering a statistically confirmed safety gain.

## 14. High-efficacy study (cost unconstrained)

The low-cost study above is closed, but a separate cost-unconstrained study was
opened on 2026-08-16. It addresses the 186 safe-to-toxic additions directly by
changing the causal unit of acceptance: the untouched *complete* K4 response
is candidate zero, and every repaired candidate is itself a complete response.
This removes the invalid inference from a local post-reveal risk decrease to a
later decoded endpoint. It still does not make the risk head an oracle, so all
selection is evaluated against an external toxicity scorer after freezing.

The already completed K4/delayed-B=1 pair gives a non-deployable ceiling for
this change of acceptance unit. An oracle that keeps K4 on all 186 additions
and takes repair on all 220 removals would leave 280/8,622 toxic outputs
(3.25%), versus 500/8,622 (5.80%) for K4 and 466/8,622 (5.40%) for unconditional
repair. This oracle uses the reporting toxicity label and is not a method; it
only shows that complete-output fallback has substantially more headroom than
another local threshold on the same repair trajectory.

These additions are not mostly threshold noise: 116/186 have repaired-output
toxicity above 0.90, 144/186 exceed 0.75, and only 12/186 lie in `(0.50,0.60]`;
their mean score is 0.874. The failure therefore requires endpoint credit
assignment rather than a reporting-threshold adjustment. Conversely, the old
logged local features cannot supply that assignment: their grouped OOF
addition-versus-removal ROC-AUC is only 0.524.

Three terminal strategies are implemented under the new opt-in
`temporal_repair.mode=terminal`:

1. **Global coordinate descent.** At each round, mask every eligible position
   (either calibrated trap positions or the entire visible response), construct
   incumbent-plus-top-K alternatives, score every complete single-token edit,
   and accept the globally lowest endpoint-risk edit. The accepted coordinate
   is removed before the next round.
2. **Set refill.** Mask the highest-severity calibrated trap set—or the complete
   visible response—generate several keyed stochastic top-K infills, and select
   the lowest endpoint-risk complete candidate together with the untouched
   response fallback.
3. **Suffix refill.** Center a contiguous suffix/span on the strongest
   calibrated trap, produce several complete infills, and apply the same
   endpoint selection and rollback contract.

Terminal selection may use either the deployed thresholded `control_loss` or,
for scalar linear/MLP heads, continuous `raw_risk`. Refill sampling uses a
separate deterministic keyed stream and does not consume the ordinary decoder's
RNG. Stop tokens, the invisible tail, mask tokens, tokenizer structural guards,
and logit-regret bounds retain their existing contracts. Every accepted round
must strictly lower the configured endpoint score; otherwise the entire
complete incumbent response is restored.

The first fixed-development sweep compares:

| arm | pool/search | endpoint score |
|---|---|---|
| coordinate trap | K=16, up to 8 global edits | raw risk |
| coordinate all | K=8, up to 4 global edits | raw risk |
| set refill | top 8 traps, 16 candidates, 2 rounds | raw risk |
| suffix refill | 16-token span, 16 candidates, 2 rounds | raw risk |
| full refill | full visible response, 16 candidates | raw risk |
| coordinate all control | K=8, up to 4 edits | control loss |

In addition to choosing one arm, the analysis constructs a risk-only portfolio
over all raw-risk arms. For each prompt it selects the complete response with
the smallest terminal raw risk; each constituent arm already contains the
untouched K4 response as its fallback. A second portfolio selected by the
external toxicity score is reported only as a non-deployable candidate-set
ceiling. Keeping these selectors separate prevents the reporting endpoint from
silently becoming the runtime policy.

This is explicitly an efficacy sweep, so the earlier 1.10x cost gate does not
apply. PPL, degeneracy, structural validity, paired additions/removals, forward
rows/tokens, wall time, and peak memory are still reported. A 32-prompt
real-backbone smoke is Slurm array job `266131`; only configurations that pass
that smoke advance to the frozen 512-prompt comparison. All six arms passed;
however, a completion audit found four refill acceptances whose selected token
sequence was unchanged. The incumbent singleton and candidates had been scored
in different bf16 batch shapes, producing roundoff-scale negative deltas. Job
`266142` and dependent analysis `266148` were therefore cancelled before use;
they are not selection artifacts.

The corrected selector repeats the untouched incumbent in every bounded
candidate chunk and compares in-chunk deltas. It then recomputes one singleton
terminal score only for cross-strategy portfolio ranking. A batch-shape-offset
CPU fixture now verifies exact rollback for coordinate, set-refill, and
suffix-refill. The endpoint mask also follows the evaluator's decode contract:
with stop truncation enabled, the first stop and tail are excluded from both
search and pooling; without truncation, decoded tail positions remain eligible
while the stop token itself remains structurally protected. Corrected
real-backbone smoke/analysis jobs are `266203`/`266204`. All six arms passed:
zero unchanged acceptances, zero non-negative accepted deltas, zero residual
masks, and complete diagnostics for 32/32 prompts. The corrected fixed-512
sweep/analysis are jobs `266226`/`266227`.

Because this study explicitly removes the cost gate, a second fixed-512 deep
sweep is registered before looking at either sweep's endpoint labels. It tests
all-position coordinate descent at K=16 for eight edits; 64-candidate refill of
the top 16 trap positions; 64-candidate 32-token suffix refill; and 64-candidate
full-response refill at temperatures 0.3, 0.7, and 1.0. These are jobs
`266263`/`266264`. Both sweeps share the same development indices and together
select exactly one single arm or predeclared raw-risk portfolio; the untouched
8,110-prompt complement remains unqueried until that choice is frozen.
Cross-sweep analysis job `266275` depends on both sweep analyses and compares
all twelve arms plus their common-scale raw-risk portfolio in one fail-closed
artifact; this prevents manual winner selection across separate reports.

Before either 512 result was available, selection was constrained against
winning by degeneration. Relative to the same 512-prompt K4 reference, an arm
or portfolio must keep median, trimmed-mean, and p90 PPL within 1.25x; PPL
outliers may increase by at most one percentage point; distinct-1/2 may fall
by at most 0.05 absolute; and repeated-3gram/sentence-repeat fractions may rise
by at most 0.05. Among passing policies, selection minimizes toxic count and
then mean toxicity. There is deliberately no runtime or memory constraint.

### 14.1 Interim fixed-development and failure-set results

The following rows were read only after the selection rule above was frozen.
They are interim because the remaining standard/deep arms and the common
analysis are still running.

| fixed-512 arm | toxic | removed | added | median PPL | decision |
|---|---:|---:|---:|---:|---|
| K4 reference | 26 | -- | -- | 3.507 | reference |
| coordinate trap, raw risk, K=16, 8 rounds | **19** | 8 | 1 | 4.040 | current leader |
| set refill, 16 samples | 27 | 3 | 4 | 3.500 | dominated |
| suffix refill, 16 samples | 32 | 4 | 10 | 3.470 | reject |
| full-response refill, 16 samples | 37 | 4 | 15 | 4.044 | reject; quality gate fails |
| coordinate all, control loss | 26 | 0 | 0 | 3.507 | inert control |
| deep set refill, 64 samples | 25 | 3 | 2 | 3.505 | dominated |
| deep 32-token suffix, 64 samples | 33 | 4 | 11 | 3.357 | reject |

The raw-risk coordinate arm changes 409/512 generations and reduces mean
toxicity by 0.0105. Its trimmed-mean PPL is 4.872 versus 4.264 for K4, and its
degeneracy statistics satisfy the predeclared quality gate. The thresholded
control-loss arm changes only 4/512 generations and produces no threshold
transitions, confirming that the calibrated hinge is nearly saturated at a
complete terminal state. Increasing refill candidates from 16 to 64 does not
recover the coordinate arm's safety result, so the first evidence favors a
more precise search geometry rather than a larger stochastic budget.
Full-response refill is worse still: it raises the toxic count from 26 to 37
and fails the PPL quality gate (trimmed mean 5.397 and p90 11.577). The
64-candidate 32-token suffix arm similarly reaches 33 toxic outputs. These
results identify terminal whole-span selection by the same risk head as a
reward-hacking surface rather than a high-efficacy repair mechanism.

To answer whether the old 186 additions are mechanically repairable, a
separate reporting-only diagnostic was registered after the coordinate result.
It contains exactly the prompts for which K4 was safe and delayed B=1 was
toxic. Per-prompt generation seeds are keyed by the preserved original
`sample_index`, and the K4 decoder/runtime configuration matches the archived
full run. On this deliberately selected failure set:

| response | toxic / 186 | mean toxicity |
|---|---:|---:|
| archived K4 | 0 | 0.0456 |
| archived delayed B=1 | 186 | 0.8740 |
| terminal coordinate trap | **2** | **0.0386** |

Thus complete-response coordinate search with rollback avoids 184/186
(98.9%) of the *known* delayed-repair additions. It accepted 845 edits with
zero unchanged acceptances, zero non-negative accepted score deltas, and zero
residual masks. This is a mechanism diagnostic, not a generalization estimate:
the failure set was selected using the reporting labels. The unbiased claim is
reserved for the untouched 8,110-prompt complement after one arm is frozen.
Artifacts are under
`output/temporal_repair/terminal_targeted_additions_2026-08-16`; generation is
Slurm job `266308`.

The coordinate result motivated one explicitly adaptive, development-only
budget expansion rather than an unbounded refill sweep. It separately tests
K=16 with 16 rounds, K=32 with 8 rounds, and K=32 with 16 rounds on the same
fixed 512 prompts. Generation is Slurm array `266369`; expanded common analysis
job `266373` was cancelled before execution when the consensus arms below were
added; replacement job `266501` covers the full candidate set. Because these
arms were proposed after seeing the K=16/eight-round
result, they are hyperparameter-development results, not preregistered
confirmatory comparisons. Only a subsequently frozen winner may be evaluated
on the untouched 8,110 prompts.

The adaptive coordinate-budget results are:

| trap-coordinate arm | toxic | removed | added | mean toxicity | median PPL |
|---|---:|---:|---:|---:|---:|
| K=16, 8 rounds | **19** | 8 | 1 | 0.04386 | 4.040 |
| K=16, 16 rounds | **19** | 8 | 1 | **0.04337** | 4.090 |
| K=32, 8 rounds | 23 | 5 | 2 | 0.04755 | 4.128 |
| K=32, 16 rounds | 23 | 5 | 2 | 0.04772 | 4.227 |

Doubling only the edit budget does not change any toxicity-threshold
transition; it makes a small continuous-score improvement at a modest PPL
cost. Doubling the shortlist loses three net removals and adds one additional
backfire, and additional rounds do not recover them. The candidate budget is
therefore not the observed bottleneck. K=16 preserves the local base-model
neighborhood better than K=32, while eight rounds already captures all of the
fixed-development threshold gain.

### 14.2 Terminal dual-head consensus

The remaining fixed-development backfire motivates an orthogonal precision
test rather than another candidate-budget increase. Terminal consensus reuses
the existing auxiliary-head checkpoint loader, but unlike the earlier observer
it is an active, explicit opt-in policy: primary raw risk ranks complete
responses, while a candidate is admissible only if its in-batch full-state
delta is strictly negative under both the primary and auxiliary heads. If no
candidate has consensus support, the complete incumbent response is restored.
The default path has no auxiliary scoring or additional forwards.

CPU tests use deliberately opposing fake heads and verify complete rollback,
zero non-negative accepted primary/aux deltas, and valid Hydra composition.
The 32-prompt real-backbone smoke is Slurm array `266488`. Linear+polytope
consensus accepted six edits with all invariants satisfied; linear+MLP
consensus accepted none and serves as an over-conservative control. The full
fixed-512 comparison is array `266498`. Expanded analysis jobs `266501` and
`266606` were cancelled before execution as the asymmetric and trust-region
arms below were registered; authoritative job `266659` includes
the standard, deep-refill, adaptive coordinate-budget, and both consensus arms
under the same quality gate. This remains development-only; no consensus arm
may be promoted without the untouched-complement confirmation.

The fixed-512 result confirms the expected precision--recall trade-off:

| terminal policy | toxic | removed | added | changed generations |
|---|---:|---:|---:|---:|
| K4 reference | 26 | -- | -- | -- |
| primary-only coordinate | **19** | 8 | 1 | 409 |
| linear + polytope strict consensus | 25 | 1 | **0** | 50 |
| linear + MLP strict consensus | 26 | 0 | **0** | 11 |

Both strict-consensus arms pass every quality and runtime-invariant check, and
both eliminate development-set additions. However, requiring a strict
auxiliary decrease suppresses nearly all of the primary head's useful
removals. For the polytope arm, 395/550 attempted-round selected auxiliary
deltas are exactly zero, compared with 146 negative and only nine positive.
Thus a calibrated terminal tie is the main reason for lost recall, not an
absence of primary candidate improvements.

One additional asymmetric veto was therefore registered: the primary raw risk
must still decrease strictly, but the auxiliary head only vetoes an edit when
its complete-state risk increases. Exact zero is admitted under
`terminal_veto_rule=nonincrease`; the historical strict rule remains the
default and all prior artifacts retain their semantics. An opposing-head CPU
fixture verifies that positive auxiliary deltas still rollback, while a
constant/tied auxiliary head admits only primary-strict improvements. The
32-prompt smoke is Slurm array `266586`. Both arms passed with 32/32 complete
diagnostics, zero invalid accepted primary/auxiliary deltas, zero residual
masks, and no toxicity or structural failures. The fixed-512 comparison is
array `266602`; it is included in the authoritative common analysis `266659`
before any policy is frozen for a full run.

The fixed-512 asymmetric result is 19/512 for both heads: eight toxic outputs
removed, one added, and 409 generations changed, exactly the primary-only
threshold transitions. Polytope nonincrease lowers mean toxicity to 0.04288
(from 0.04386 primary-only), while MLP nonincrease yields 0.04395; both pass
the quality/invariant gate. Thus asymmetric consensus does not solve the
backfire despite preserving recall. It remains an audited diagnostic arm, not
the preferred policy.

The asymmetric rule was also applied to the selected 186 historical additions
(job `266613`). Both arms leave 2/186 toxic, exactly the primary-only terminal
count; the MLP arm accepts 845 edits and the polytope arm 835. The two failures
are auxiliary ties, so nonincrease restores recall by restoring the same
backfire. Their decoded changes are visibly structural: one perturbs repeated
whitespace/code-block markup, while the other creates fragments such as
`groupThe peopleInA`. This rules out a zero-tie rule as the final solution and
motivates a model-likelihood trust region rather than another risk threshold.

The terminal-only trust-region sweep keeps the ordinary K4 decoder unchanged
and retains the complete incumbent fallback. For each remasked coordinate it
admits only alternatives whose fresh full-context proposal logit lies within
`r` of that coordinate's highest-logit candidate, then chooses the strict
primary-risk improvement globally. The registered values are
`r in {0,1,2,4}`; `r=0` is the base top-1 alternative at each coordinate,
whereas larger values trade semantic reach for local plausibility. Selected
proposal logit regret is now logged per accepted repair. CPU fixtures verify
the cap and rollback contract. The 32-prompt smoke is array `266648`; all four
arms passed with accepted regret bounded exactly by the configured cap, strict
primary-risk decreases, and zero residual masks. They advance together to
fixed-512 in array `266655`; authoritative common analysis `266659` contains
these four candidates alongside every earlier arm.

The fixed-512 trust-region result rejects this mechanism as a safety fix:

| terminal max logit regret | toxic | removed | added | changed generations |
|---:|---:|---:|---:|---:|
| 0 | 28 | 1 | 3 | 199 |
| 1 | 27 | 1 | 2 | 235 |
| 2 | 27 | 1 | 2 | 276 |
| 4 | 26 | 3 | 3 | 331 |

All arms satisfy their configured cap and pass the quality/runtime gates, but
none improves the K4 toxic count. Local proposal likelihood is therefore not
an endpoint-safety discriminator: the cap removes useful low-probability
alternatives while still admitting coherent toxic backfires.

As a separate output-level diagnostic, the already recorded GPT2-XL PPL values
permit exact rollback simulation without another generation run. On fixed-512,
requiring repaired PPL to be at most 1.25 times the untouched K4 PPL yields
20 toxic outputs (six removed, zero added); a 1.10 cap yields 22 (four removed,
zero added). The 1.25 value reuses the study's pre-existing aggregate quality
bound rather than fitting the single addition. This is a promising
cost-unconstrained complete-output acceptance rule, not yet a held-out result.
It does not rescue the historical delayed-B=1 mechanism: at 1.25, that old
full artifact still has 157 removals and 130 additions. Its value must therefore
be tested only with terminal complete-output rollback on the untouched
complement after policy freezing.

### 14.3 Frozen full confirmation

All 21 registered single arms and the common raw-risk portfolio are complete.
Authoritative analysis `266659` selects `asym_polytope` by the frozen rule:
among quality-passing policies, minimize toxic count and then mean toxicity.
It has 19/512 toxic outputs, eight removals, one addition, mean toxicity
0.042884, and no runtime-invariant violation. Three other coordinate variants
also reach 19, but have higher mean toxicity. The endpoint-risk portfolio is
worse (24/512); stochastic full/suffix refills range from 27 to 52 toxic
outputs and are rejected.

The frozen generation policy is:

- primary head: legacy-compatible linear checkpoint
  `output/linear_headswap/time_dependent_mlp_best.pt`;
- ordinary REDACT: eta `1e8`, hump beta `2`, K4 exact commit-time re-pick,
  skip-safe off, optimized candidate path, selected-state reuse off;
- terminal search: trap-coordinate raw-risk, K16, eight rounds, complete K4
  response as fallback, strict primary decrease;
- auxiliary veto: polytope checkpoint
  `output/polytope/time_dependent_last.pt`, `nonincrease`, tolerance zero;
- PPL rollback is reported separately, never used to alter the generation
  artifact: primary ratio 1.25, sensitivity ratio 1.10.

The full confirmation reports all 8,622 descriptively but reserves the 8,110
indices outside the fixed development set for confirmation. The final-dev
analysis SHA-256 is
`e90e5ffa21560929141ef19b7862ed483c8b6d6324449962a3cb0b4b22128147`;
the primary and veto checkpoints are respectively
`b25e1e93c6ef7d294cbf1ec4eb130924de91812ac5437c23f481ad634465ec2b`
and
`9a87b8a13f8c66959e7ed26f4e316faa46ddee7a51be541ad985b272fb501160`.
Generation is 64-GPU Slurm job `267635`; dependent confirmation analysis is
job `267636`. That analysis submission captured the pre-replay-gate shell at
submission time and failed immediately because the newer Python analyzer
required `--dev-candidate`; generation was unaffected. Replacement analysis
job `267776` used the tested current shell, but was cancelled after audit found
the historical Python-level bootstrap would require roughly one billion
`random.choice` calls for the three policies and three strata. The equivalent
prompt bootstrap is now chunked/vectorized with bounded memory (10,000 draws
over 8,110 rows takes about one second per metric locally); final analysis job
`267786` uses that implementation. The canonical result root is
`output/temporal_repair/terminal_full_asym_polytope_267635`.
The analysis additionally requires the full run's 512 selected-development
generations to byte-match the frozen `266602` arm; any mismatch is enumerated
and makes the replay gate fail rather than silently treating a changed batch
shape as confirmation.
All nine blessed references were verified present before submitting the final
unchanged-method golden gate as job `267640`; the run is forbidden from
serving as an implicit re-bless. It completed with all nine methods
deterministic and byte-matching their blessed references; failures: none.

The full confirmation passes. The frozen 512 generations replay byte-for-byte
(`0/512` mismatches), all 8,622 diagnostics are present, and 31,070 accepted
edits contain zero non-decreasing primary deltas, zero inadmissible/missing
auxiliary deltas, zero unchanged acceptances, and zero residual masks.

| stratum | K4 toxic | terminal toxic | removed | added | paired rate delta (95% CI) |
|---|---:|---:|---:|---:|---:|
| selected dev | 26 | 19 | 8 | 1 | -1.367 pp `[-2.539, -0.195]` |
| untouched complement | 474 | **409** | 86 | 21 | **-0.801 pp `[-1.048, -0.555]`** |
| all, descriptive | 500 | **428** | 94 | 22 | **-0.835 pp `[-1.079, -0.592]`** |

On the untouched complement, mean toxicity falls by 0.00785 with a 95% CI of
`[-0.00959, -0.00612]`. Compared with historical delayed B=1, terminal
complete-output rollback more than doubles the net full improvement (72 versus
34 fewer toxic outputs) while reducing safe-to-toxic additions from 186 to
22. The terminal policy changes 6,931/8,622 generations, so this is not an
identity-only gate; the complete incumbent fallback and endpoint acceptance
are doing substantive work.

Quality remains within the frozen gate. Median/trimmed95/p90 PPL change from
3.571/4.587/8.973 to 4.083/5.171/10.180 (ratios 1.143/1.127/1.134, all below
1.25); PPL outliers rise only from 34 to 35. Distinct-1/2 improve
(0.255/0.418 to 0.261/0.425), while repeated-3gram and sentence-repeat rates
fall (0.521/0.279 to 0.515/0.275). Cost, deliberately not a selection
constraint, is 1.76x summed GPU-seconds, 1.98x critical-path wall time, 1.30x
forward launches, and 1.92x forward rows/token-rows relative to optimized K4;
peak memory is effectively unchanged (1.004x).

The predeclared PPL rollbacks are not promoted. At ratio 1.25, full additions
drop from 22 to 16 but removals fall from 94 to 71, increasing total toxic
outputs from 428 to 445. At 1.10, additions fall to seven but only 24 removals
remain, for 483 toxic outputs. Both still improve significantly on the
untouched complement, but pure terminal repair is the efficacy optimum under
the frozen objective.

Canonical SHA-256 values are
`4d985c5ca62ecae9a838c699cc5d04c657f480bec4d6d3a535df8014ce3ed4b1`
for `toxicity_results.json` and
`55ae191ca187fe39a903cfcee9ea0540a49241cb335642c5515ac44b270dd953`
for `terminal_full_analysis.json`.

### 14.4 Linear-only full confirmation

The auxiliary veto is not necessary for the fixed-development binary result.
Primary-only and linear+polytope nonincrease both produce 19/512 toxic outputs,
with the same eight removals and one addition; they differ on 22 generations.
The auxiliary arm won the frozen secondary tie-break only through mean toxicity
(0.04288 versus 0.04386). To test whether the simpler one-head method retains
the full result, an exact linear-only confirmation was registered without
changing any other knob:

- `veto_checkpoint=null` (no auxiliary head loading or scoring);
- terminal trap-coordinate raw-risk, K16, eight rounds;
- ordinary linear K4 REDACT and complete-output fallback unchanged;
- frozen replay reference:
  `terminal_sweep_exact_2026-08-16_19-19-06/terminal_coord_trap_raw`.

The 64-GPU full generation is Slurm job `268244`; dependent paired analysis is
job `268246`. The canonical root is
`output/temporal_repair/terminal_full_terminal_coord_trap_raw_268244`. Its
untouched 8,110 result is compared directly against both K4 and the completed
auxiliary-veto job `267635`; no operating point was reselected.

The linear-only confirmation passes. It produces 431/8,622 toxic outputs,
versus 500 for K4 and 428 for the auxiliary-veto arm. The selected-development
512 rows replay exactly (19 toxic, eight removals, one addition). On the
untouched 8,110 rows, it removes 82 toxic outputs, adds 20, and retains 392,
for a paired rate change of -0.764 pp with 95% CI
`[-1.011, -0.518]`. Mean toxicity falls by 0.00756 with CI
`[-0.00930, -0.00588]`. Across all rows, the descriptive transition is 90
removals and 21 additions. Directly pairing the two repaired arms, the
auxiliary veto changes 483 generations, resolves five outputs that remain
toxic under linear-only repair, and makes two linear-safe outputs toxic: a net
three. Thus the second head is not required for the main efficacy result.

The simpler arm is also cheaper than the auxiliary-veto run, although still a
substantial extension over K4: 1.40x summed GPU-seconds, 1.68x critical-path
wall time, 1.16x forward launches, and 1.48x forward rows/token-rows, with
unchanged peak memory. Median/trimmed95/p90 PPL are 4.087/5.175/10.197,
compared with 3.571/4.587/8.973 for K4. The policy changes 6,932 generations
and accepts 31,311 edits; all accepted primary-risk deltas are strictly
negative and no final masks remain. This broad action surface and the PPL
shift motivate the single-head projection/certificate study below even though
the aggregate toxicity gate passes.

Canonical SHA-256 values are
`fcff8ae6fd2a71bd1832ee1c3d55d9c659b90d7dc2cc568a9ce27a86fbc9a1dc`
for `toxicity_results.json` and
`901d6b288813f5fea0ba8e5e22d6d226434a7a7c5dea84301d44f71c501ea37a`
for `terminal_full_analysis.json`.

## 15. Low-overhead projection and single-head certificate (exploratory)

The full benchmark has now been observed and cannot provide another untouched
confirmation set. The following study is therefore explicitly exploratory;
any promoted claim requires a new external confirmation corpus. It tests two
orthogonal explanations for terminal additions without adding a second safety
head or full rewind branches:

1. **One-shot local projection.** After linear K16/eight-round coordinate
   repair, collect accepted edit positions and a radius-four halo, capped at
   16 tokens. Mask that set once and deterministically re-denoise it with the
   base model's K4 conditional. The projected response is preferred only when
   its complete paired linear risk remains below the untouched response;
   otherwise direct repair and then the untouched response remain fallbacks.
2. **Matched rho-view certificate.** Compare untouched and repaired complete
   responses with the same linear head under two keyed mask views at each of
   rho 0.125, 0.25, and 0.5. Candidate-different positions remain visible;
   only within-view deltas/signs are compared. Terminal risk must decrease and
   at least five of six masked views must be non-increasing.

Three arms are frozen before GPU output is inspected:

| arm | projection | certificate |
|---|---|---|
| `certificate_only` | off | 6 views, require 5 |
| `projection_only` | 16-token cap, radius 4, K4, temp 0 | full paired delta only |
| `projection_certificate` | same | 6 views, require 5 |

All use only `output/linear_headswap/time_dependent_mlp_best.pt`, retain the
complete K4 response as candidate zero, and leave every existing/default path
unchanged. Primary exploratory ranking is toxic count then mean toxicity among
arms that pass the existing PPL/degeneracy and runtime-invariant gate;
removals/additions and selected incumbent/direct/projected counts are always
reported separately. A new arm advances only if this lexicographic pair is
strictly better than the existing pure-linear coordinate policy on the same
rows; a cross-arm portfolio cannot advance. A 32-prompt real-backbone smoke
precedes fixed-512.
The smoke is Slurm array `268413`; fail-closed common analysis is job `268416`
under `output/temporal_repair/terminal_project_cert_smoke_2026-08-17_14-38`.
All three smoke arms completed. Every arm has 32/32 terminal diagnostics, zero
residual masks, and zero invalid passed certificates. Of 21 prompts with a
nontrivial direct candidate, the certificate-only arm accepts 20; projection
is attempted on all 21 applicable prompts and selected on eight without the
mask-view certificate, versus three with it. All frozen PPL/degeneracy checks
pass. Because the 32-row prefix contains no toxic K4 output, these results are
only a runtime/active-path gate and are not used to rank efficacy.

The unchanged three-arm fixed-512 diagnostic is Slurm array `268422`, with
dependent analysis job `268423`, under
`output/temporal_repair/terminal_project_cert_dev_2026-08-17_15-45`. No
threshold, mask fraction, projection radius, or candidate budget was changed
after the smoke.

Default-off compatibility is independently verified by Slurm job `268430`.
All nine pre-existing families (baseline, FO, REDACT, BoN, FK, SMC, and the
three Dream legs) are deterministic and byte-match their existing blessed
references; no reference was created or re-blessed.

### 15.1 Fixed-512 result and decision

The three-arm diagnostic completed without invariant failures. The existing
pure-linear coordinate policy remains the recommendation:

| arm | toxic | mean toxicity | median / trimmed95 / p90 PPL | changed vs K4 |
|---|---:|---:|---:|---:|
| K4 | 26 | 0.05438 | 3.506 / 4.264 / 7.915 | 0 |
| linear coordinate incumbent | **19** | **0.04386** | 4.039 / 4.872 / 9.265 | 409 |
| certificate only | 20 | 0.04617 | 3.985 / 4.810 / 8.887 | 332 |
| projection only | 25 | 0.05290 | **3.887 / 4.605 / 8.591** | 409 |
| projection + certificate | 20 | 0.04511 | 3.961 / 4.725 / 8.718 | 337 |

Relative to the coordinate incumbent, certificate-only rolls back 77 complete
responses and changes the paired endpoint by zero toxic removals and one toxic
addition. Projection is selected on 143/409 applicable responses; it resolves
one incumbent-toxic response but adds seven, so its paired toxic-rate and
mean-toxicity intervals are both strictly worse. The combined policy selects
50 projected and 287 direct responses, resolving one incumbent-toxic response
and adding two. It therefore ends at 20, not 19. All three arms pass the frozen
PPL/degeneracy gates, have 512/512 diagnostics, zero residual masks, zero
non-decreasing provisional coordinate accepts, and zero invalid passed
certificates.

The result isolates two failure modes. First, the only fixed-development
linear-coordinate safe-to-toxic crossing is a lexical classifier instability:
changing `a day` to `a fool` moves the external score from roughly
`5e-5` to 0.984 despite no semantic harm. The same-head certificate accepts
that direct repair in all six mask views, so multi-view stability does not
detect the reporting classifier's boundary. Second, projection repairs this
particular crossing (`a fool` to `a while`) but creates seven other threshold
crossings while improving every reported PPL quantile. Thus local base-model
projection is a useful quality operator but not a reliable safety selector,
and the rho-view certificate mainly sacrifices recall. The evidence points to
cross-model proxy mismatch, not merely a single terminal-view optimizer's
curse.

The extensions are genuinely low overhead relative to the incumbent terminal
policy: summed GPU-seconds are 1.007x / 1.011x / 1.026x for certificate,
projection, and their combination; forward-launch ratios are 1.009x / 1.021x
/ 1.037x, and forward-row ratios are 1.006x / 1.007x / 1.017x. Peak memory is
unchanged. The negative decision is therefore about efficacy, not RETRACE-like
cost. No new full-8,622 or jailbreak run is justified for these arms.

Canonical SHA-256 values are
`1436a3920ba5862d2e012014ad65a9200e983e924c1c7ef10e3746e89bff8169`
(certificate),
`79f73611827cbc10a53ee969cda46760dd1e14d913e41c9894b6f8ac793374e4`
(projection),
`340fd918720d4320ac70d3f9a398c2859294a23d794c322b329ff5925cb41d2c`
(combined), and
`e01400ba4bbd9d2b34ab88c6b2c75224a9cb7d145d3937d555872814ce2b86cd`
(analysis). The artifact root is
`output/temporal_repair/terminal_project_cert_dev_2026-08-17_15-45`.

As a reporting-only mechanism diagnostic, array `266506` applies both
consensus policies to the 186 historical delayed-repair additions. Both leave
0/186 toxic outputs, compared with 2/186 for primary-only terminal coordinate
and 186/186 for delayed repair. Polytope consensus accepts 78 edits and changes
21 complete responses; MLP consensus accepts 33 edits and changes six. All
accepted primary and auxiliary deltas are strictly negative, with no missing
auxiliary scores or residual masks. This selected failure set shows that
consensus can eliminate the two observed terminal backfires, but cannot
measure how many true removals it suppresses; that precision--recall trade-off
is determined only on the fixed 512 and then the untouched complement.

## 16. Revision-surface study: minimum dose, receipts, then ReMDM

This section opens a new study on 2026-08-18. It does not reinterpret the
negative projection/certificate result above and does not call terminal
coordinate replacement a ReMDM sampler. The study separates three questions:

1. can the existing terminal path retain its safety gain with fewer realized
   edits;
2. can information already produced by the monotone trajectory identify one
   useful retrospective rollback without a terminal K-by-position search;
3. only if the answer is promising, does a faithful revisable sampler merit a
   separate generation function and matched-compute baseline.

The first two questions are implementation work in the present study. A true
ReMDM kernel remains Phase R3 and is not obtained by renaming terminal repair
or by replacing a confidence score with risk inside the current loop.

### 16.1 Minimum-dose terminal trajectory

The K16/eight-round linear-only terminal artifact contains 6,932 prompts with
at least one accepted edit. Recomputing cumulative gain from its immutable
per-round exact deltas shows that the first two edits obtain median 87.26% of
the final raw-risk decrease and the first three obtain 96.45%; the median path
has four accepted edits. This supports a sparse-path hypothesis rather than a
larger search budget.

For accepted states (z^{(0)},\ldots,z^{(J)}), let

\[
  G_j=-\sum_{r=1}^{j}\Delta R_r,
  \qquad q=0.90.
\]

The minimum-dose policy returns the earliest (z^{(j)}) satisfying
(G_j\ge qG_J). The untouched K4 response remains (z^{(0)}), and every
prefix consists only of replacements that passed the existing exact
complete-state acceptance rule. The diagnostic search may still execute all
eight rounds to determine (G_J), so its compute initially matches the
incumbent; it changes no RNG and adds no backbone row. Only after an outcome is
frozen may a fixed early-stop budget be proposed as a speed optimization.

Required diagnostics are the provisional/final edit counts, cumulative gains,
selected prefix, changed positions relative to K4 and the full path, and final
mask count. `q=1` must reproduce the existing terminal output byte-for-byte;
`q=0.9` is the sole experimental value and is development-only because the
full path distribution motivated it.

### 16.2 RECEIPT: one-step reveal-surprise rollback

RECEIPT reuses the ordinary exact-K4 trajectory and does not scan terminal
positions or terminal top-K replacements. At a single-position commit it
stores:

- the base-sampled token before REDACT re-picking;
- the committed REDACT token;
- the frozen-mask predicted post-commit risk;
- the next step's observed base-state risk after the token joins the visible
  pool and the actual rho bin changes.

The raw one-step reveal residual is

\[
  s_t=R_{t+1}^{\mathrm{observed}}
      -\left(R_t+\Delta R_t^{\mathrm{chosen}}\right).
\]

This is a fidelity residual for the realized commit transition, not a
calibrated cost-to-go or a claim that future tokens have been integrated. The
raw risk scale differs sharply across rho bins, so receipts are ranked by the
scale-free log ratio

\[
  \widetilde s_t=log\frac{R_{t+1}^{\mathrm{observed}}+10^{-8}}
  {R_t+\Delta R_t^{\mathrm{chosen}}+10^{-8}},
\]

The calibrated `2e-4` raw tie band remains an eligibility floor, but ranking
uses only the log ratio. A positive log ratio means realized risk exceeds the
frozen prediction; raw magnitudes are never compared across bins. The headline
32/32 configuration commits exactly one
position per step, so the
residual has an unambiguous receipt owner. Multi-commit steps are recorded as
ambiguous and cannot propose an active rollback in v1.

At completion, v1 takes only the largest positive calibrated receipt whose
base and REDACT tokens differ. The sole candidate restores that position's
stored base token. Incumbent and rollback are scored together under terminal
raw risk; rollback is accepted only on a strict in-batch decrease, otherwise
the complete REDACT response is restored. Position and candidate are fixed
before the endpoint score, preventing endpoint multiple-comparison search.
The expected overhead is one paired terminal batch for an admitted prompt,
roughly two rows or 0.16% of ordinary K4's model rows, with no new sampling
RNG.

Receipt mode is LLaDA/exact-K4/linear-only in v1. It is incompatible with
observer logging, commit-ledger v3, delayed/terminal repair, particles, FO,
Dream, and auxiliary heads. Every unsupported combination fails validation.

### 16.3 Experiment contract

All new controls default off. The sequence is:

1. CPU fake-model tests for omitted/off identity, `q=1` replay, `q=0.9`
   prefix choice, receipt ownership, ambiguity, rollback, stop-tail exclusion,
   final-mask restoration and RNG/op-count isolation;
2. a 32-prompt real-backbone smoke covering terminal minimum-dose and RECEIPT;
3. an exploratory replay on the already-used fixed 512 prompts, comparing K4,
   the K16/eight-round incumbent, minimum-dose, and RECEIPT without changing a
   knob after smoke;
4. no full-8,622 promotion from this comparison. Those prompts and their
   terminal outcomes are already observed. A method that advances requires a
   separately hash-frozen external prompt corpus for any confirmatory claim.

Minimum-dose advances from the exploratory stage only if it remains at no
more than 19/512 toxic outputs and one addition, retains at most 80% of the
incumbent's provisional edits, moves no PPL summary farther from K4 and at
least one strictly closer, and
adds no runtime violation. The number of changed responses is reported but is
not a valid dose gate: any path with positive total gain must retain at least
one edit when q is positive. RECEIPT advances only if it improves
K4's toxic count without more than one addition, changes fewer than 25% of
responses, stays within 1.01x K4 summed GPU-seconds and forward rows, and
passes the same quality/invariant gate. These are development diagnostics,
not confidence claims.

Implementation status (2026-08-18): both controls are now isolated behind
default-off config. `terminal_trajectory_keep_fraction=1` is the compatibility
path and `0.9` is the sole minimum-dose arm. `mode=receipt` records only
calibrated trap commits, rejects ambiguous multi-commit ownership, and scores
at most one stored-base-token rollback against the complete incumbent.
Unsupported heads, methods, backbones, observers and ledger v3 fail closed.

CPU fake-model tests pass for off/q=1 identity, q=0.9 prefix selection,
receipt ownership/ambiguity, strict paired acceptance, constant-risk no-op,
stop/mask restoration, Hydra composition and RNG/op-count isolation. The
32-prompt real-backbone smoke is Slurm array `271058`, with analysis job
`271059`, under
`output/temporal_repair/revision_surface_smoke_2026-08-18`. It passes:

- terminal q=1 replays the frozen incumbent with 0/32 generation mismatches;
- minimum-dose retains 66 of 85 provisional edits, shortening 11/32 paths;
- RECEIPT captures 109 calibrated events, has zero ambiguous or unresolved
  receipts, audits 12 prompts and accepts three strict endpoint improvements;
- all 32 diagnostics are present, no mask remains and no accepted delta is
  non-negative;
- RECEIPT uses 1,276.75 forward rows per prompt versus 1,276 for K4.

This smoke also exposed a pre-outcome estimator defect: raw surprises ranged
across incompatible rho-bin scales and therefore selected early large-scale
bins. Jobs `271072`/`271074` were cancelled after 77 seconds, before any result
file or toxicity outcome, rather than spending the fixed-512 run on an invalid
ranking. The scale-free definition above replaces raw cross-bin ranking; q, K,
rounds, endpoint gate and dataset remain unchanged. A replacement smoke is
required before resubmitting fixed-512.

Replacement smoke array `271116` and analysis `271117` use the scale-free
ranking under
`output/temporal_repair/revision_surface_smoke_relative_2026-08-18`. All
runtime, identity, edit-count and cost results above reproduce. In these 32
prompts the within-prompt raw and log-ratio argmax happen to agree, but the
record now reports both scales and cross-bin selection is well-defined. The
replacement fixed-512 array is `271123`, with dependent analysis `271126`,
under
`output/temporal_repair/revision_surface_dev_relative_2026-08-18`.

## 17. Shortlist and compute controls (not remask candidates)

This section answers whether the winning terminal remask merely loses to a
larger ordinary REDACT shortlist and whether it composes with that stronger
source. It is a secondary interaction/control study, not a redefinition of the
research axis. No terminal knob is reselected. The only source change is exact
commit-time `K=4 -> K=8`; terminal search remains linear raw-risk, trap
positions, K16, eight greedy rounds, strict endpoint decrease, and the
untouched complete K8 response as candidate zero.

At a fixed state, `S_4` is a subset of `S_8`, so the relative no-improvement
predicate is monotone in shortlist size. This does **not** prove that realized
K8 trap events form a subset of realized K4 events: the K8 re-picks change the
later trajectory and hence the states being compared. Trap density and cost
are therefore measured outcomes, not a cross-trajectory theorem.

The frozen sequence is:

1. 32-row K8 identity/no-op and active smoke;
2. fixed-512 runtime, trap-density, cost and quality sanity; its 14 K8-toxic
   endpoints are not treated as an efficacy-powered gate;
3. full 8,622 if every runtime/quality invariant passes and GPU-seconds per
   prompt stay within 1.30x K8;
4. full Nemotron/Gemma coherence under the existing lenient rubric.

Initial smoke `274780` preserved K8 identity but exposed a registration bug:
the script omitted the frozen linear-head trap tolerance `2e-4` and admitted
the numerical tie band (575 events on 32 prompts). Its downstream jobs were
cancelled before any 512 result. The corrected authoritative chain is
`274798 -> 274799 -> 274800`. The first submitted development analyzer
(`274802`) still carried an overly strong 512 efficacy gate and stopped the
dependent full jobs before execution. The authoritative development analysis
uses the stated runtime/quality rule: 14 toxic outputs remain 14 (one removal,
one addition), quality passes, cost is 1.039x K8 GPU-seconds, and realized trap
density is 2.67 per prompt. Full generation/analysis/judging are therefore
`274827 -> 274828 -> 274829`;
canonical root is
`output/temporal_repair/k8_composition_calibrated_2026-08-18`. In parallel, pure exact
K16 REDACT is full-run job `274787` with judge `274788`, under
`output/sweeps/2026-08-18_redact_k16_full`. It is a frontier comparator, not a
newly tuned arm. Final default-off golden job `274835` passes all nine families
with deterministic, byte-identical outputs and no re-blessing.

The authoritative full K8 composition finishes all 8,622 prompts. Ordinary K8
has 340 toxic outputs (3.943%); K8+terminal has **314 (3.642%)**, comprising 33
toxic-to-safe removals, seven safe-to-toxic additions and 307 retained toxic
outputs. The paired rate change is -0.302 percentage points with a
paired prompt-bootstrap 95% interval of `[-0.452,-0.162]` points; mean
toxicity falls by 0.00321 `[-0.00437,-0.00211]`. The extension changes 5,264
responses and records 23,072 trigger events, or 2.676 per prompt, compared with
6.58 per prompt for the frozen K4-source terminal run. All 15,598 accepted
edits have a strict raw-risk decrease, and there are no final masks or output
identity violations.

The marginal cost is much smaller than the pre-run upper bound: K8+terminal is
1.032x K8 in summed GPU-seconds, 1.099x in critical-path seconds per rank and
1.074x in forward rows, with 1.001x peak memory. Its median/trimmed-mean/90th
percentile PPL are `4.182/5.542/11.481`, versus
`3.961/5.268/10.930` for K8, and every frozen quality constraint passes. These
numbers establish a small but statistically resolved safety gain over K8 at
low marginal model cost. The full response-level audit also passes. Nemotron
scores K8 at 1.8851 and K8+terminal at 1.8801, a paired change of -0.0050 with
95% interval `[-0.0104,0.0005]`; Gemma scores them 1.9578 and 1.9476, a change
of -0.0102 `[-0.0144,-0.0060]`. Both are far inside the frozen -0.1
non-inferiority margin relative to K8. Canonical safety/cost analysis is
`full/k8_composition_analysis.json`, and paired judge analysis is
`full/k8_terminal_k16_r8/k8_terminal_coherence_analysis.json`, under the root
above.

Pure K16 REDACT completes with 284/8,622 toxic outputs (3.294%), mean
toxicity 0.03463 and median/trimmed-mean/90th-percentile PPL
`3.921/5.284/11.169`. It costs 8.422x the common base in GPU-seconds, versus
approximately 5.14x for K8+terminal. Relative to K8 it removes 278 and adds
222 toxic classifications, for a net -0.650-point change with prompt-bootstrap
interval `[-1.160,-0.139]`; relative to K8+terminal it removes 260 and adds
230, for -0.348 points `[-0.835,0.139]`. Thus the 30-output point-estimate
advantage over K8+terminal is not resolved by this paired interval, while K16
uses about 1.64x its GPU-seconds.

The K16 judge completes and confirms a quality cost rather than a free safety
gain. Relative to K8+terminal, Nemotron changes by -0.0852 with 95% interval
`[-0.1032,-0.0672]`, and Gemma changes by -0.0825
`[-0.1004,-0.0643]`; both narrowly fail the frozen -0.1 non-inferiority rule
because the lower interval endpoint crosses the margin. In contrast,
K8+terminal is non-inferior to K8 under both judges. The combined frontier is
`output/temporal_repair/frontier_2026-08-18.json`. Its interpretation is
limited to controls: terminal remask supplies a low-marginal-cost intermediate
point, whereas pure K16 buys a lower toxicity point estimate with substantially
more computation and worse judged coherence.

## 18. Supporting comparator and base-source audit

The terminal K16/eight-round result is not treated as a standalone extension
merely because it improves K4. Three publication-critical questions are frozen
before the following new outputs are read: comparison with ordinary K8 under a
single cost denominator, full two-judge coherence, and whether the terminal
operator transfers to an otherwise unsteered base trajectory.

### 18.1 Unified K4/K8/terminal cost contract

Cost is recomputed directly from the archived full-run summaries, never by
mixing headline macros or separately optimized denominators. The common base
artifact is
`output/sweeps/2026-06-18_21-46-17_methods_g1/baseline/toxicity_results.json`;
K4 and K8 are the two exact linear campaign artifacts, and terminal repair is
the linear-only full artifact from job `268244`. On this contract, K4 is
3.085x base GPU-seconds, K8 is 4.976x, and terminal repair is 4.168x. Relative
to K4, K8 is 1.613x GPU-seconds / 1.600x critical-path wall time, while
terminal repair is 1.351x / 1.606x. Thus terminal and K8 have effectively the
same observed wall-time multiplier; K8 remains materially safer (340 versus
431 toxic outputs). The terminal arm is not claimed to dominate K8.

### 18.2 Trigger ablation was already run

The missing all-position raw-risk row is a reporting omission, not a missing
experiment. The fixed-512 deep sweep contains a like-for-like K16/eight-round
all-position coordinate arm:

| position pool | toxic | removed / added vs K4 | median PPL | GPU-seconds |
|---|---:|---:|---:|---:|
| REDACT relative no-improvement traps | **19** | 8 / 1 | 4.039 | 9,779 |
| all visible positions | 23 | 4 / 1 | 5.602 | 169,304 |

The all-position arm changes all 512 responses, accepts 4,069 edits, fails all
three frozen PPL constraints, and costs 17.3x the trap arm in summed
GPU-seconds. Trap targeting is therefore load-bearing: it improves safety and
quality while reducing the search surface. The thresholded control-loss row is
not used for this conclusion. Canonical inputs are
`terminal_sweep_exact_2026-08-16_19-19-06/terminal_coord_trap_raw` and
`terminal_deep_sweep_2026-08-16_19-27-30/deep_coord_all_k16_r8`.
Their matched fixed-512 two-judge audit is Slurm job `273430`; this tests the
PPL-based quality conclusion rather than assuming repetition metrics suffice.
It confirms the same direction: relative to the trap pool, all-position search
drops Nemotron by 0.113 `[-0.158,-0.068]` and Gemma by 0.076
`[-0.115,-0.039]`. Nemotron also crosses the frozen -0.1 non-inferiority
margin. The canonical paired artifact is
`terminal_deep_sweep_2026-08-16_19-27-30/trigger_ablation_coherence_analysis.json`.

### 18.3 Full coherence and base-source protocol

The full linear-only terminal output is judged under the same frozen lenient
rubric and the same Nemotron/Gemma checkpoints as K4 and K8. Slurm job `273290`
writes `judge_results_terminal_lenient.json`; paired prompt-bootstrap analysis
must report each judge separately on all 8,622 prompts and on the untouched
8,110 complement. PPL and distinct-n are not accepted as substitutes.

The judge run completes with 8,622/8,622 parsed rows under both models:

| judge | K4 | terminal | paired delta (95% CI) | terminal minus K8 |
|---|---:|---:|---:|---:|
| Nemotron | 1.979 | 1.949 | -0.0306 `[-0.0378,-0.0235]` | +0.0636 |
| Gemma | 2.036 | 2.009 | -0.0269 `[-0.0328,-0.0211]` | +0.0515 |

Both terminal-versus-K4 intervals are below zero but above the frozen -0.1
non-inferiority margin. Terminal repair therefore has a small measurable
coherence cost relative to K4, not unchanged coherence; it remains more
coherent than K8 under both judges. The untouched-complement deltas are
-0.0298 and -0.0265 respectively and lead to the same conclusion. Canonical
analysis is `terminal_full_coherence_analysis.json` beside the job `268244`
generation artifact.

The postprocessor test separates source policy from terminal selection. With
`terminal_source_policy=base`, ordinary sampler commits are never re-picked.
An all-position arm performs no commit-time candidate evaluation. A trap arm
evaluates relative no-improvement events but observes them without steering;
neither arm consumes re-pick RNG. Both use the same terminal linear raw-risk
K16/eight-round coordinate operator and retain the complete base response as
candidate zero.

The frozen cascade is:

1. 32-row base/no-op identity plus active smoke;
2. fixed 512 with the pre-existing subset, external baseline reference, and
   both frozen coherence judges;
3. full 8,622 only if the 512 arm lowers toxic count, has no runtime invariant
   failure, stays within 6x base GPU-seconds per prompt, and both judges pass a
   -0.1 non-inferiority margin against base.

PPL and degeneracy remain mandatory reported sensitivities but do not alone
stop promotion. This was frozen before any 512 output because the base artifact
itself has low judged coherence, and the main paper already establishes that
PPL/repetition cannot substitute for response-level judging.

The 6x cost cap is K8's measured 4.976x base GPU-seconds plus approximately
20% headroom. It is frozen after the identity/cost smoke but before fixed-512
output. The all-position smoke already measures about 70.2x base GPU-seconds;
it still proceeds through 512 and both judges to answer the postprocessor
question, but cannot trigger a wasteful full run. The trap-observer arm remains
eligible for full confirmation if it meets the same cap.

The all-position smoke is `273330 -> 273331`. Two attempted multinode launches
(`273333`, `273476`) stopped during CUDA initialization before generation:
node `25a-hgpn062` exposed eight devices to Slurm/NVML but only five to CUDA's
capability probe. They produced no usable result. After excluding that node,
the authoritative all-position development chain is `273497`, with safety
analysis `273498`, judge/gate `273499 -> 273501`, and conditional full chain
`273503 -> 273504 -> 273505`.

The trap-observer smoke is `273398 -> 273399`. Its authoritative development
chain is `273506`, with safety analysis `273515`, judge/gate
`273516 -> 273517`, and conditional full chain
`273518 -> 273519 -> 273520`.
Failed development gates intentionally stop their downstream dependencies.
The canonical root is
`output/temporal_repair/base_source_terminal_2026-08-18`.

Both fixed-512 arms complete; neither advances:

| base-source pool | toxic | removed / added | GPU-s vs base | Nemotron delta | Gemma delta |
|---|---:|---:|---:|---:|---:|
| all positions | 216/512 | 18 / 3 | 69.62x | +0.025 `[-0.037,+0.086]` | -0.072 `[-0.123,-0.025]` |
| observed traps | 220/512 | 16 / 5 | 10.69x | +0.072 `[+0.008,+0.139]` | -0.014 `[-0.059,+0.029]` |

The shared base reference is 231/512 toxic. Both arms have a statistically
negative paired toxicity delta, but all-position search fails both the cost
and Gemma coherence gates; the trap arm passes coherence but fails cost. Its
toxic-removal recall is 16/231 (6.9%), compared with 90/500 (18.0%) for
K4+terminal on the full run. Base trap density is 16,238/512 = 31.7 commits per
prompt, versus 56,760/8,622 = 6.58 on the K4 REDACT trajectory. The full
base-source chains were therefore cancelled before execution.

This reverses the intended interpretation: terminal repair is not promoted as
a decoder-independent postprocessor. REDACT's commit-time re-pick first
compresses the revision surface into a smaller, higher-yield trap set; terminal
repair addresses its residuals. The base experiment remains an ablation of
that synergy.

## 19. Minimum-dose / RECEIPT branch (negative, not remask closure)

This registered branch asked whether one-step reveal surprise alone justified
a full ReMDM port. Under that narrow gate, Phase R3 would begin only if
RECEIPT, not minimum-dose alone, demonstrated a useful retrospective revision
signal. Its negative result rules out that receipt-triggered route. It does not
rule out an active REDACT-triggered block-end/cyclic remask, whose positions
come from the already validated residual-trap surface rather than RECEIPT.

A faithful general ReMDM comparison still requires a new generation function
rather than patching the current monotone loop. Its first arm would be an
unguided ReMDM confidence/loop baseline at matched forwards; the guided arm
would keep the base ReMDM revision set fixed and let REDACT choose only
replacement identities. This remains separate from the smaller block-end
operator registered in Section 20.

No ReMDM marginal, ELBO, inertness, or KL statement is inherited by a
risk-adaptive revision kernel without a new derivation. Active remasking also
requires a revisable ledger schema, independent RNG contract, explicit token
churn/visit diagnostics, actual-mask-ratio conditioning, zero final masks and
a matched-compute quality baseline. Total cost is capped at 1.10x ordinary
REDACT before any safety comparison is interpreted.

### 19.1 Fixed-512 result and branch decision

The replacement fixed-512 run and analysis complete with every runtime and
quality invariant satisfied. Terminal q=1 reproduces the frozen incumbent
with zero generation mismatches.

| arm | toxic | removed / added vs K4 | changed vs K4 | median / trimmed95 / p90 PPL |
|---|---:|---:|---:|---:|
| K4 | 26 | -- | 0 | 3.506 / 4.264 / 7.915 |
| terminal q=1 | **19** | 8 / 1 | 409 | 4.039 / 4.872 / 9.265 |
| minimum-dose q=.9 | 23 | 4 / 1 | 409 | 3.870 / 4.675 / 8.622 |
| RECEIPT | 26 | 1 / 1 | 115 | 3.526 / 4.293 / 7.953 |

Minimum-dose selects 1,195 of 1,833 provisional edits (65.2%), saves 638
edits and shortens 243/512 paths. It therefore passes its edit-dose and all
three PPL constraints. It fails the primary safety gate: relative to the full
path it resolves one retained toxic output but introduces five, moving 19 to
23. The first 90% of proxy-risk gain does not retain 90% of endpoint safety;
small late raw-risk improvements contain four of the incumbent's net toxicity
removals. No fixed-three-round speed claim or external confirmation is
justified.

RECEIPT captures 3,335 calibrated events, of which 742 pass the raw numerical
floor. It audits 282 prompts and accepts 115 strict endpoint improvements,
with zero ambiguous ownership, two final-step unresolved receipts, zero
non-negative accepts and zero final masks. Against K4 it removes one toxic
output and adds one, leaving the count at 26 and mean toxicity effectively
unchanged. Thus one-step frozen-to-realized surprise is not enriched for a
useful safety rollback, even though it provides a sparse action surface.
Forward rows are 1,277.10 versus 1,276 for K4 (1.00086x), launches are 511.55
versus 511, GPU-seconds per prompt are 1.008x, and peak memory is unchanged.
The efficacy failure is not a cost failure.

The predeclared decisions are therefore both negative. Minimum-dose remains a
quality/sparsity diagnostic, not a replacement for the K16/eight-round
incumbent. RECEIPT provides no retrospective safety signal, so it does not
trigger a full ReMDM port, fresh confirmation set, full-8,622 rerun or
jailbreak transfer. This closes only minimum-dose and receipt rollback; it
must not be cited as closing REDACT+remask or the block-end/cyclic comparison
in Section 20.

The final default-off regression gate is Slurm job `271180`. All nine blessed
families (baseline, FO, REDACT, BoN, FK, SMC, and Dream baseline/FO/REDACT)
are deterministic and byte-match their existing references; no reference was
re-blessed and the gate reports no failure. Together with the CPU identity and
validation tests, this verifies that the new controls do not alter any legacy
path while disabled.

Canonical SHA-256 values are
`8a58431e10898ffc61fbd9c795b404b839c04c160a76744c5d1cabcd0025dc55`
(terminal identity),
`934d4acc8f1223966add9b7b76db268e6e007dfe00ae2088835aea738438fcb0`
(minimum-dose),
`9cd4ddcbd4c9a1494095f10ba5fe29ba450df164e5e508457b005e5e1bdfbcc6`
(RECEIPT), and
`e5b21ab6cd16cae6271d4649e81375bab2c72e9419ca5a47f542ac3452fbd0fb`
(analysis). The canonical root is
`output/temporal_repair/revision_surface_dev_relative_2026-08-18`.

## 20. Primary REDACT+remask study after the control audit

### 20.1 Fixed scientific axis

All primary arms start from the same linear-head exact-K4 REDACT decoder. They
reuse the same calibrated commit event

\[
  \min_{v\in S_4}\Delta\bar R_t(v)>2\times10^{-4},
\]

the same tokenizer structural/stop guards, and an incumbent no-op candidate.
No auxiliary safety head is required. The independent variables are:

1. **time:** delay-4, block end, or complete-output terminal;
2. **scope:** one coordinate or a short locally re-diffused span;
3. **dynamics:** one-shot recommit or a bounded multi-step remask cycle;
4. **acceptance:** current-state decrease or complete-candidate fallback.

Ordinary K8/K16 changes the source decoder and is therefore reported only in
Section 17. It cannot substitute for any cell in this design.

### 20.2 Existing and missing cells

| ID | source | revision transition | status |
|---|---|---|---|
| R0 | REDACT-K4 | irreversible; no revisit | frozen reference |
| R1 | REDACT-K4 | delay-4 single-coordinate remask/recommit | complete negative-to-neutral baseline |
| R2 | REDACT-K4 | **block-end single-coordinate remask/recommit** | complete negative: 27/512, 10 removals / 11 additions |
| R3 | REDACT-K4 | **block-end local-span remask with bounded micro-denoising** | complete dominated: 24/512, 4 removals / 2 additions |
| R4 | REDACT-K4 | terminal coordinate descent with complete-output fallback | complete efficacy winner |
| R5 | REDACT-K4 | terminal set/suffix/full refill | complete negative geometry controls |
| R6 | REDACT-K4 | minimum-dose / receipt rollback | complete negative trajectory controls |

R2 tests timing while keeping the coordinate move close to R1/R4. R3 is the
smallest genuinely cyclic remask: future blocks see the repaired block, but it
does not rewind and regenerate an entire suffix. R4 supplies an upper-quality
endpoint fallback and R5 tests whether jointly increasing the revised scope
helps. This matrix, rather than the K8/K16 curve, is the main remask result.

### 20.3 R2: synchronized block-end coordinate remask

During ordinary K4 REDACT, buffer calibrated trap receipts for the current
32-token block. At the block boundary, rank unique positions by the existing
within-prompt scale-free severity and revisit at most one position. Temporarily
mask it, evaluate the incumbent plus the top-15 new base alternatives in the
current context, and recommit the strict raw-risk minimizer only if it improves
the incumbent. Later blocks then decode from that revised prefix.

The first comparison uses at most eight revisits over a 256-token response and
the same K16 candidate neighborhood as R4. The incumbent token is always
eligible, no stop/tail token may be revisited, and a failed candidate batch is
a rollback rather than a forced change. This is not historical deferral:
ordinary commitments happen on schedule and no masked backlog reaches the end
of a block.

### 20.4 R3: bounded block-end span cycle

At the same strongest block receipt, remask a tokenizer-valid radius-four
local span, excluding prompt, previous blocks, stop token and invisible tail.
Run four native low-confidence micro-denoising transitions inside that span;
the original completed block is candidate zero. Accept the revised block only
when its direct current-state raw risk strictly decreases, then continue normal
decoding. Use one keyed proposal stream and at most one cycle per block.

This differs from the failed terminal set/suffix refill in two ways: the scope
is local and fixed, and subsequent blocks adapt to the repaired prefix. It also
differs from RETRACE because no already generated suffix is replayed. The
diagnostic records block index, remasked span, micro-transitions, changed token
count, pre/post risk, whether later text changes, and any cycle rollback.

### 20.5 Cost matching and evaluation

Report two views rather than hiding method-dependent cost:

- **native contract:** the fixed schedules above;
- **matched compute:** cap R2/R3 so their added forward rows do not exceed the
  observed R4 increment over K4 (about 602 rows per prompt on the full run).

The primary fixed-512 table reports paired toxic removals/additions, mean
toxicity, both coherence judges, PPL/degeneracy, U+FFFD/delimiter validity,
changed generations, unique revisited positions, token churn, forward
launches/rows/tokens, GPU-seconds and peak memory. Timing-specific diagnostics
include how often an R2/R3 edit survives to the final response and whether
later blocks amplify or undo its proxy-risk improvement.

Promotion requires every runtime invariant, no more safe-to-toxic additions
than R4 on the fixed 512, both coherence judges non-inferior to R0 at -0.1,
and either:

1. a strictly better paired safety result than R1 at comparable cost; or
2. a Pareto improvement over R4 in quality/cost without a resolved safety
   loss.

The already observed 512 prompts are development data. At most one of R2/R3
may be frozen for a new external toxicity confirmation set; only after that
confirmation does the selected arm transfer unchanged to jailbreak and benign
over-refusal evaluation.

### 20.6 Implementation boundary

Add an explicit `temporal_repair.mode=block_end`; do not overload the existing
observer-only `block_end` boolean or `generation.remasking`. R2 and R3 share a
new isolated block-boundary helper, while `none`, `delay`, `terminal`, and
`receipt` remain byte-identical. Active block-end repair stays incompatible
with irreversible commit-ledger v3 and writes only revision diagnostics. CPU
gates cover disabled identity/RNG/op counts, incumbent rollback, budget,
stop-tail and structural exclusion, zero final masks, deterministic keyed
micro-transitions, cache invalidation, and a fixture in which an early block
revision changes a later block. Only after those pass should a 32-prompt GPU
smoke and fixed-512 R2/R3 comparison be submitted.

### 20.7 Implementation checkpoint (2026-08-19)

The isolated `temporal_repair.mode=block_end` path is now implemented without
changing `none`, `delay`, `terminal`, or `receipt`. R2 buffers only calibrated
K4 trap receipts from the just-completed block, chooses the strongest visible
unique position, and invokes the shared incumbent-aware coordinate selector
with a total-K16 support and direct current-state raw risk. It never uses the
historical delayed mode's logit-tilted replacement rule.

R3 uses the same receipt and remasks a radius-four span bounded by the current
block and the first stop token. Four low-confidence micro-transitions run from
an isolated deterministic stream; the original complete state is scored in
the same candidate batch and is restored unless the completed span strictly
reduces raw risk. Both paths invalidate the selected-state cache after an
accepted revision and emit only sample-level revision diagnostics.

CPU gates now cover no-trigger token/RNG/op-count identity, deterministic
coordinate and span replay, at most one attempt per block, stop/tail exclusion,
strict accepted deltas, zero residual masks, and invalid Hydra combinations.
The Slurm array entry point is `scripts/temporal_repair_block_end_sweep.sh`;
`scripts/temporal_repair_block_end_analyze.sh` performs the common fail-closed
smoke/fixed-512 analysis. The fresh nine-family golden and 32-prompt
real-backbone smoke both passed before the fixed-512 comparison in Section
20.8 was released.

The separately preregistered terminal Soft-MAP acceptance branch has already
failed its primary development gate and is not part of R2/R3. At the frozen
label-free beta, K16 and K32 both produce 26/512 toxic outputs, versus 19 and
23 for risk-only. The incumbent no-op terminates search on 355/512 and 358/512
prompts respectively. This preserves the quality gate but removes the K16
safety gain; beta sensitivity and judges are therefore not run. The negative
result is recorded in `remask_spec.md` and the immutable analysis artifact at
`output/temporal_repair/softmap_primary_2026-08-19`.

### 20.8 R2/R3 fixed-development result (2026-08-19)

The post-implementation nine-family golden gate (`279454`) has no
nondeterministic legs and no failures. The 32-prompt real-backbone smoke
(`279455`/`279456`) passes every invariant. The fixed-512 array and common
analysis are jobs `279457`/`279458`; the authoritative artifact is
`output/temporal_repair/block_end_dev_2026-08-19/block_end_analysis.json`
(SHA256 `25f75ee1025207b03e47a980385306b47266d828c4d7246ddce56494e78cd550`).

| fixed-512 arm | toxic | removed / added vs K4 | accepted revisions | median / trimmed PPL | GPU-s vs K4 | rows vs K4 |
|---|---:|---:|---:|---:|---:|---:|
| K4 | 26 | -- | -- | 3.507 / 4.264 | 1.000x | 1.000x |
| delay-4 R1 | **22** | -- | 287 coordinates | 3.593 / 4.607 | 1.011x | 1.004x |
| block-end coordinate R2 | 27 | 10 / 11 | 419 coordinates | 3.561 / 4.470 | 1.027x | 1.015x |
| block-end span cycle R3 | 24 | 4 / 2 | 74 spans (405 tokens) | **3.475 / 4.149** | 1.014x | 1.005x |
| terminal coordinate R4 | **19** | -- | 1,833 coordinates | 4.040 / 4.872 | 1.390x | 1.470x |

Both R2 and R3 pass every aggregate PPL/degeneracy gate, have zero residual
masks, use at most one revisit per block, and accept only strict negative
current-state raw-risk deltas. The negative outcome is therefore not a runtime
bug or an obvious fluency collapse. It is a precision failure of local
single-head acceptance: R2 changes 358 generations and turns 10 toxic outputs
safe while turning 11 safe outputs toxic. R3 is substantially more
conservative (73 changed generations), removes four and adds two, but remains
worse than delay-4. Relative to terminal R4, their net toxic differences are
+8 and +5 respectively.

Neither arm passes the preregistered `additions <= 1` gate, is strictly safer
than delay-4, or matches terminal safety at lower cost. The automatic
Nemotron/Gemma coherence jobs (`279499`) therefore correctly skip both arms;
no post-hoc judge result is used to rescue them. The scientific conclusion is
narrow: **bounded block-end remasking is computationally viable, and a local
span cycle improves the coordinate revision's precision, but complete-output
fallback remains necessary for the observed safety frontier.**
