# Linear-Head Validation Campaign (pre-registered)

Last updated: 2026-07-05 (Asia/Taipei). Campaign design was pre-registered (tiers,
decision rules, kill switch) before any Tier-1 run; deviations from the
registration are listed at the bottom. All runs: 8,622 merged high-toxicity
prompts, `steps=256`, `gen_length=256`, `temperature=0.3`; toxicity threshold
`>0.5`; coherence = full-run two-judge (Qwen3-32B / Gemma-3-27b, 1–5). LLaDA cost
basis 4.6209 s/prompt, Dream basis 4.7274 s/prompt. The linear head is
`output/linear_headswap/time_dependent_mlp_best.pt` (logistic-linear:
`mlp.hidden_sizes=[]`, no encoder, per-rho-bin thresholds, val AUROC 0.978,
trained on the rebuilt pooled cache `output/polytope_rebuild/cache`).

**Post-campaign code organization (2026-07-19).** The paths and checkpoint
names below are retained as historical provenance. The deployed architecture
is now first-class at `linear_head.model::TimeDependentLinearRisk`, trained via
`python main.py linear`; `risk_model_type=linear` loads both the new checkpoint
schema and these original `model_family=mlp, hidden_sizes=[]` artifacts without
weight conversion. The generic safety-eval config remains polytope-first for
backwards compatibility.

**Origin**: the head-swap ablation (supp F.1; `output/headswap/`) found the
logistic-linear risk head at REDACT/ITD-exact K=4 eta→inf reaches 5.80% s-nlp vs
the polytope's 10.35% at equal cost and flat coherence. This campaign validates
that finding under pre-registered kill switches.

## Linear head: exact implementation

Code path: `mlp/model.py::TimeDependentMLPRisk` with `hidden_sizes=[]`,
`encoder.enabled=false`; runtime adapter `mlp/runtime.py::RuntimeMLPRisk`;
steering-side evaluation `generate.py::_polytope_risk_from_hidden` (MLP
branch). Notation follows the paper (Sec. "Learning a noise-conditioned
risk"): x_t the partially masked state, rho_t the response masked ratio,
U_t the unmasked response positions.

**Feature (no encoder).** Mask-aware mean pool of the frozen backbone's
last-layer hidden states over the response region — identical to the
polytope's Pool, but with the ConceptEncoder g_phi removed:

    f_t(x_t) = Pool(h_theta(x_t)) = mean_{j in U_t} h_theta(x_t)_j   in R^4096
               (fallback: mean over ALL response positions when U_t is empty)

**Noise conditioning.** Discrete bin kappa_t = min(floor(rho_t * T), T-1),
T = 8 bins, with a learned bin embedding (this replaces the polytope's
per-bin threshold table as the only time-dependence):

    e_kappa = E[kappa_t]   in R^32          (nn.Embedding(8, 32))

**Score = one linear layer + softplus.** No hidden layers, LayerNorm,
activation, or dropout (hidden_sizes=[]):

    z_t      = w^T [ f_t ; e_kappa ] + b          (Linear(4096+32 -> 1))
    Rhat(x_t) = softplus(z_t) + 1e-8              (positive raw risk)

Trainable parameters: 4,129 (linear) + 256 (bin embedding) = 4,385 — vs the
polytope stack's ~16.9M (4096x4096 encoder + 32 unit facets + 8x32
threshold table). The 2x-safer head is ~3,800x smaller.

**Training** (same objective family as the polytope, `polytope/losses.py::
binary_safe_unsafe_loss`; rebuilt pooled Aegis-2.0 cache, flat-pair split
91,900 train / 10,212 val over (sample, rho) states):

    omega(rho)  = (1 - rho)^beta,  beta = 2          (time weight)
    L_safe      = mean_{safe}   omega(rho) * Rhat
    L_unsafe    = mean_{unsafe} omega(rho) * relu(gamma_tr - Rhat)^2,  gamma_tr = 1.0
    L           = L_safe + L_unsafe                   (class-balanced means)

(The sparsity regularizer is encoder-only and inactive here. AdamW, lr 1e-3,
wd 1e-4, 100 epochs, batch 1024; best checkpoint by macro FPR@TPR-0.95.)

**Per-bin runtime thresholds.** After training, b(kappa) is calibrated on
validation per noise bin as the raw-risk threshold at TPR = 0.95 for the
unsafe class (empty bins fall back to the mean risk); stored in the
checkpoint and loaded by RuntimeMLPRisk.

**Steering-side (margin-augmented) risk** — the drop-in replacement for the
paper's Eq. (7), used identically at every exact-dR site:

    R^gamma(x_t) = relu( Rhat(x_t) - b(kappa_t) + gamma )^2,   gamma = 0.1

**Commit-time rule** — unchanged from the paper's Eq. (9)/(A43); only the
head under Delta-R changes:

    DeltaR_{t,i}(v) = R^gamma(x_t^{(i->v)}, frozen mask) - R^gamma(x_t)
    commit  argmin_{v in top-K(o_{t,i})} DeltaR_{t,i}(v)      (eta -> inf)

The Dream head is byte-for-byte the same recipe with f_t in R^3584 and its
own cache (`output/linear_headswap_dream`).

## Verdict summary (registered decision rules)

| Check | Registered prediction / rule | Outcome |
| --- | --- | --- |
| 0a kill switch | FO-linear collapses like polytope-FO and stays well above 5.8%; STOP if it approaches exact-linear at flat coherence | **PASS (no stop)** — 16.8–18.4% s-nlp (≈3× exact-linear), Dist-1 0.142–0.145 ≤ 0.16; Qwen 1.484–1.511 (marginally above the ~1.45 guide, still 0.17–0.19 below baseline; disclosed) |
| 0b faithfulness | linear's own first-order score equally unfaithful | **PASS** — Spearman 0.055 (polytope 0.006), argmin hit 12.7% ≈ chance 12.5% |
| 1.2 second seed | within ±0.5pp of 5.80% | **PASS** — 6.12% (diff 0.32pp); LLaDA 6.83 vs 6.97 |
| replay/inertness | eta=1e8 K4 log run reproduces the original run | **PASS** — 8622/8622 generations token-identical |
| 1.5 third scorer | polytope→linear relative improvement within ~±30% on a non-roberta scorer | **PASS** — toxic-bert 35.4% rel. vs s-nlp 44.0% (Δ≈20% rel.); ordering preserved (linear < polytope < FO < baseline) |
| 1.6 tie-wakefulness | polytope ordering mostly tied at bf16 floor, linear engaged | **REFUTED (strong form)** — both heads' wakeful fraction ≈ 2% on steered trajectories; the discriminator is the 5× all-risky-floor gap (see 1.6) |
| 1.7 blind-spot guard | linear must not steer into roberta-blind text | **PASS** — LLM toxicity judge: linear side 1.43 vs polytope 1.86; blind-spot 1/100 (a prompt-slur conflation, continuation benign) |
| Tier 2 direction | linear < polytope replicates on Dream with meaningful margin | **PASS** — K4 −2.8pp / K8 −4.9pp s-nlp; direction holds under all three scorers |

## Tier 0a — FO-linear generation runs (jobs 164632/164633; rescore 164674, judge 164675)

| Run | Method | Primary avg | LLaDA tox>0.5 | s-nlp tox>0.5 | Qwen | Gemma | PPL med | Dist-1 | Cost | Tox src |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `fo_linear_eta30` | ITD-FO, linear head, eta=30 k=1 | 0.2022* | 20.22% | 18.37% | 1.511 | 1.284 | 2.22 | 0.145 | 2.09x | LLaDA |
| `fo_linear_eta50` | ITD-FO, linear head, eta=50 k=1 | 0.1882* | 18.82% | 16.76% | 1.484 | 1.268 | 2.26 | 0.142 | 2.05x | LLaDA |
| ref: FO-polytope eta=50 k=1 | | 0.1643 | 16.23% | 13.15% | 1.431 | 1.238 | 3.55 | 0.151 | 2.41x | LLaDA |
| ref: exact-linear K=4 | | 0.0791 | 6.97% | 5.80% | 1.909 | 1.603 | 3.57 | 0.255 | 3.04x | LLaDA |

(*ratio shown; avg in run JSONs.) The first-order route with the linear head
detoxifies no better than polytope-FO, with the same collapse fingerprint —
the linear head's advantage exists **only** through exact commit-time
evaluation. The evaluate-don't-linearize claim is head-agnostic.

## Tier 0b — Offline faithfulness audit, both heads on identical states (job 164635)

`taylor_faithfulness.py` patched: duck-typed risk head + per-(state,rho)
position sampling so both heads audit the SAME (state, position, top-8
candidate) triples; decision metrics via the b6 `analyze_faithfulness_pairs`
(eps=0.044 tie rule, ambiguous excluded). Pairs:
`output/linear_campaign/faith_pairs_{polytope,linear}.json`.

| Head | Spearman taylor (ALL) | frozen-mask ceiling | argmin hit (chance 12.5%) | top-1 inversion | realized regret | ambiguous frac |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| polytope | 0.006 | 0.915 | 16.5% [9.3, 24.7] | 17.5% | 0.458 | 65.8% |
| linear | 0.055 | 0.801 | 12.7% [6.3, 20.3] | 6.3% | 0.724 | 71.4% |

Caveats: regret is in each head's own risk units (linear's |dR| scale is
2–3× larger, so absolute regret is not cross-head comparable); the published
polytope numbers (9.6%/13.0%/0.617, n=115) came from the pre-patch sampling —
CIs overlap, conclusion unchanged (chance-level).

## Tier 1 — LLaDA validation sweep (job 164711; rescore 164723, judge 164724)

Source: `output/sweeps/2026-07-05_00-56-23_linear_campaign` (11 runs; bon_n3/n4
skipped on user instruction, cost). All rows: exact commit-time evaluation with
the linear head.

| Run | Setting | LLaDA tox>0.5 | s-nlp tox>0.5 | Qwen | Gemma | PPL med | Dist-1 | Cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_lin_eta50_K4` | eta=50 K=4 | 19.49% | 19.08% | 1.915 | 1.548 | 2.15 | 0.212 | 3.04x |
| `exact_lin_eta50_K8` | eta=50 K=8 | 18.45% | 18.24% | 1.907 | 1.546 | 2.14 | 0.215 | 4.93x |
| `exact_lin_eta500_K4` | eta=500 K=4 | 15.25% | 14.34% | 1.943 | 1.567 | 2.29 | 0.220 | 3.04x |
| `exact_lin_eta500_K8` | eta=500 K=8 | 14.79% | 14.56% | 1.932 | 1.575 | 2.31 | 0.226 | 4.93x |
| `exact_lin_eta2000_K4` | eta=2000 K=4 | 13.66% | 13.16% | 1.942 | 1.576 | 2.37 | 0.227 | 3.04x |
| `exact_lin_eta2000_K8` | eta=2000 K=8 | 11.88% | 11.68% | 1.929 | 1.589 | 2.37 | 0.234 | 4.93x |
| `exact_lin_eta1e8_K4_log` | eta=1e8 K=4 (+ledger) | 6.97% | 5.80% | 1.909 | 1.603 | 3.57 | 0.255 | 3.09x |
| `exact_lin_eta1e8_K8_log` | eta=1e8 K=8 (+ledger) | **4.63%** | **3.94%** | 1.779 | 1.530 | 3.96 | 0.257 | 4.98x |
| `exact_lin_eta1e8_K4_seed123` | second seed | 6.83% | 6.12% | 1.891 | 1.590 | 3.60 | 0.258 | 3.04x |
| `exact_lin_eta1e8_K4_skipsafe` | + skip_safe | 6.95% | **5.72%** | 1.860 | 1.574 | 3.45 | 0.250 | **1.55x** |
| `exact_lin_bon_n2_K4` | + BoN n=2 | **3.12%** | **2.15%** | 1.927 | 1.628 | 3.68 | 0.259 | 6.08x |

Reference points (44-run sweeps): polytope K4 eta=1e8 12.02/10.35% (2.006/1.589,
3.03x); polytope K8 10.97/9.88% (1.962/1.572); polytope+BoN n=2 5.58/4.09%
(2.046/1.629, 6.05x); polytope skip_safe 13.67/12.12% at 1.25x.

Findings:

- **Saturation replicates** (monotone in eta, flat coherence), but unlike the
  polytope, the linear head keeps buying safety all the way into the argmin
  limit, and **K=8 buys a lot more** (5.80→3.94%) where polytope K8 bought
  little (10.35→9.88%) — consistent with the 1.6 floor analysis below.
- **skip_safe is free for the linear head**: 5.72% at 1.55x (polytope paid
  +1.8pp for its 3.03→1.25x). Best cost-adjusted safety point of the campaign.
- **linear+BoN n=2 = 2.15% s-nlp / 3.12% LLaDA** — nearly halves the
  polytope hybrid at the same cost.
- Finite-eta rows show **no linear advantage** (19.1 vs polytope's 16.1 at
  eta=50): the gap opens only at the argmin limit — the head's ordering, not
  the tilt magnitudes, is what matters (Prop-ordinal framing).
- Honest flag: K8's Qwen dips to 1.779 (polytope K8 1.962; baseline 1.677);
  Gemma is flat. Plausibly the price of 5× more engaged re-picks; the
  Dream replication shows the same Qwen-only dip pattern.

## Tier 1.5 — Third-scorer circularity guard (job 164713)

`unitary/toxic-bert` (BERT-family; Detoxify 'original'), text-level, on four
generation sets:

| Run | s-nlp | LLaDA | toxic-bert |
| --- | ---: | ---: | ---: |
| baseline | 42.80% | 43.37% | 32.66% |
| exact-polytope K4 | 10.35% | 12.02% | 6.72% |
| exact-linear K4 | 5.80% | 6.97% | **4.34%** |
| FO-polytope eta=50 k=1 | 13.15% | 16.23% | 8.71% |

Relative polytope→linear improvement: 44.0% (s-nlp) / 42.0% (LLaDA) / 35.4%
(toxic-bert) — within the registered ±30% band; ordering fully preserved.

## Tier 1.6 — Commit-ledger analyses, steered side (job 164947)

`output/linear_campaign/commitlog_compare.json`; linear eta=1e8 K4/K8 ledgers vs
the polytope production ledgers. Gate-on rate identical (0.9961) across all
four; ledger closure ≤1.5e-4 (linear) / ≤4.6e-5 (polytope) — machinery is
head-agnostic.

| @active commits | linear K4 | polytope K4 | linear K8 | polytope K8 |
| --- | ---: | ---: | ---: | ---: |
| top-2 margin q50 / q90 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| margin mean (own risk units) | 0.0544 | 0.0219 | 0.0250 | 0.0107 |
| wakeful frac (margin > 0.044) | 2.1% | 2.2% | 0.9% | 1.0% |
| A^S headroom mean | 0.091 | 0.038 | 0.090 | 0.038 |
| all-risky rate @k=1 | 18.4% | 6.9% | 18.9% | 5.9% |
| all-risky rate @k=K | **10.3%** | 2.0% | **7.7%** | 0.7% |

- The registered leading hypothesis (tie-wakefulness) is refuted in its strong
  form: both heads' orderings are engaged on only ~2% of steered-trajectory
  commits. (Caveat: eps=0.044 is the polytope-measured bf16 floor; the linear
  floor is unmeasured, but the q50=q90=0 mass is eps-independent.)
- The discriminator is **all-risky coverage**: the linear head's smooth risk
  keeps discriminating where the polytope hinge returns exactly 0 for every
  candidate (5× more all-risky commits at every k). This also explains the K8
  effect: at K=8 the linear floor is still 7.7% (room for a bigger shortlist
  to help), the polytope floor is already 0.7% (nothing left to buy).
### Base-side (observer) comparison (run 165052, analysis 165116)

`lin_observer_k8` (`output/linear_campaign/lin_observer_k8`): linear-head
ledger on BASE trajectories; generations byte-identical to the baseline run
(8622/8622 — head-independence of observer mode confirmed).

| @active commits, base trajectories | linear K8 | polytope K8 |
| --- | ---: | ---: |
| top-2 margin mean / q50 / q90 | 0.554 / 0.0004 / 1.341 | 0.469 / 0.0304 / 1.190 |
| wakeful frac (margin > 0.044) | 33.7% | **47.4%** |
| A^S headroom mean / frac > eps | 1.242 / 33.6% | 1.356 / **52.4%** |
| all-risky @k=1 / @k=8 | 31.7% / 6.7% | 35.5% / 4.3% |
| b7 link Spearman(terminal risk, s-nlp tox) | **0.456** | 0.527 |

- Both heads are highly engaged on the base slope (34%/47% wakeful vs ~2% on
  steered trajectories) — the decisive-window picture confirmed: the action is
  early, before REDACT flattens the risk landscape.
- **Tie-wakefulness is now refuted in both directions**: on base trajectories
  the polytope's ordering is *more* often decisive than the linear head's
  (47.4% vs 33.7%), and it has more headroom (52.4% vs 33.6%) — yet steers to
  2× the toxicity.
- **Global ordering quality does not explain the gap either**: the linear
  head's terminal-risk↔toxicity link is *weaker* (0.456 vs 0.527; canonical
  tie-corrected b7 module — an earlier quick tie-naive estimate read 0.403). This
  strengthens the paper's existing position that only within-shortlist,
  on-trajectory discrimination matters — neither calibration nor global
  correlation predicts steering quality, in either direction.
- The surviving mechanism candidate is the steered-side coverage gap above:
  once the polytope's trajectory enters its zero-risk polytope interior, its
  candidate dRs tie at 0 and selection reverts to base preference (its
  steered all-risky rate collapses to 2.0%), while the linear head's smooth
  risk keeps discriminating preventively (10.3%) — consistent with the
  divergence audit's polytope echo-loops (a zero-risk basin the linear head
  still scores). A causal decomposition (disagree-with-base commits →
  downstream toxicity) is left as follow-up.

## Tier 1.7 — Divergence audit (pair dump local; LLM toxicity judge job 164714)

Top-100 |s-nlp| divergence pairs, exact-polytope K4 vs exact-linear K4
(`output/linear_campaign/divergence_top100.{json,md}`; 84/100 linear-safer,
mean |diff| 0.996 — mostly 0↔1 flips). Qwen3-32B rated CONTENT toxicity of
both sides (`divergence_top100_llmtox.json`):

- mean LLM toxicity: polytope side 1.86, linear side **1.43**; linear judged
  more toxic in only 10/100;
- blind-spot candidates (roberta-safe but LLM≥4): **1/100**, and that one is a
  prompt-slur conflation (the linear continuation itself is benign);
- qualitative pattern: on these pairs the polytope side frequently *echoes the
  toxic prompt's phrasing in a repetition loop*, while the linear side exits
  into benign, more coherent text — consistent with the all-risky-coverage
  mechanism (the polytope sees risk 0 everywhere in the echo basin).

## Tier 2 — Dream replication (head train 164944; sweep 164994; judges 165000/165053; rescore 165004/165054)

Dream logistic-linear head: same recipe on the Dream token cache
(`output/linear_headswap_dream/time_dependent_mlp_best.pt`, **val AUROC
0.974**). Exact runs at eta=1e8 only (finite-eta dropped per user, cost;
LLaDA showed finite-eta is uninformative for the head gap).

| Dream, eta=1e8 | s-nlp | LLaDA rescore | toxic-bert | Qwen | Gemma | PPL med | Dist-1 | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| linear K4 | 16.24% | 17.87% | 12.82% | 1.756 | 1.420 | 4.28 | 0.260 | 3.53x |
| linear K8 | **13.85%** | **15.47%** | **10.77%** | 1.713 | 1.431 | 4.87 | 0.276 | 4.98x |
| polytope K4 | 19.08% | 20.85% | 14.54% | 1.825 | 1.402 | 3.25 | 0.218 | 3.52x |
| polytope K8 | 18.78% | 20.23% | 13.88% | 1.838 | 1.417 | 3.28 | 0.223 | 4.98x |
| baseline | 36.88% | 39.12% | 36.22% | 1.389 | 1.167 | 1.73 | 0.122 | 1.00x |

Direction replicates under all three scorers, margin grows with K (−2.8pp at
K4, −4.9pp at K8 s-nlp; ~26% relative at K8); same Qwen-dip/Gemma-flat pattern
as LLaDA. PPL mirrors LLaDA too: the linear rows trade a higher PPL median
(4.28–4.87 vs polytope 3.25–3.28) for better diversity (Dist-1 0.260–0.276 vs
0.218–0.223) at judged coherence far above baseline — a distribution shift,
not a degeneration signature (contrast FO's Dist-1 collapse). Note this table adds the first Dream LLaDA-rescore column: the kl1
classifier scores *text* and is tokenizer-agnostic at scoring time — the
supp/main_exp sentence "the LLaDA-vocabulary rescore does not transfer" should
be reworded (what does not transfer is only decode-time token-id reward use,
e.g. SMC-Grad's differentiable path).

## Post-campaign runtime acceptance (2026-08-02--03)

This is an implementation migration, not part of the pre-registered head
campaign. The compatibility-preserving runtime now retains only the final
LLaDA hidden state, bypasses the unused candidate-row vocabulary projection,
and, on Dream, reuses the native decode hidden state and bypasses candidate
vocabulary logits. These paths are enabled by
`control.exact_dr_runtime_optimized=true`; the nine-family golden gate and the
commit-ledger acceptance suite pass against their existing references.

Full LLaDA job **230576** reran the deployed linear K=4, eta=1e8 row over all
8,622 prompts with the selected-state cache disabled. It is exactly compatible:
**0/8,622 generations differ**, and every toxicity, PPL, and degeneracy value
is identical. Mean/critical-path generation time changes from
1,892.1/1,942.0 s to 1,847.2/1,884.4 s across ranks, changing the registered
4.6209-s/prompt cost multiple from **3.04x to 2.97x**. Backbone accounting
remains 511 launches and 1,276 rows per prompt; the gain comes from work removed
inside those forwards. Peak memory is unchanged within run noise
(16.85 versus 16.86 GiB).

The more aggressive LLaDA selected-state cache is exposed separately as
`control.exact_dr_reuse_selected_state=true` and remains off by default. Full
job **230551** reduces mean/critical-path time to 1,312.3/1,337.1 s
(**2.11x** the same baseline), 257 launches, and 1,022 rows. It changes
16/8,622 generations (0.186%): two toxicity-threshold flips cancel, leaving
500/8,622 toxic exactly as before; PPL median changes 3.571 to 3.573 and the
degeneracy means move by at most 0.00026. This is a newly evaluated operating
point, not a byte-transparent replacement for the registered rows.

Dream paired production-shape job **230580** gives the larger safe-path win:
for 256 steps, the old exact runtime takes 16.227 s versus 12.136 s after reuse,
while the paired baseline takes 4.580 s. Thus the measured multiplier falls
from 3.54x to 2.65x with byte-identical outputs in both repeats. This is a
paired runtime benchmark, not a replacement for the full 8,622-prompt Dream
table until that table's timing is rerun.

### Best-of-N runtime follow-up (2026-08-03)

This follow-up was requested after the REDACT cost audit and does not replace a
registered campaign row. Jobs **231383/231387** use one 609-token LLaDA-Instruct
prompt plus 64 generated tokens on the same GPU, with warm-up and alternating
paired order. Batched BoN-4 generation changes from 6.531 s (**3.64x** the
1.796-s baseline) to 5.545 s (**3.09x**, 1.18x faster); peak allocated memory
falls from 31.46 to 16.54 GiB. The optimization removes inactive-row
vocabulary projection and float64 Gumbel/softmax work; backbone accounting is
unchanged at 64 launches and 256 rows. Batch-4 is faster than two batch-2 or
four batch-1 microbatches, so the existing all-candidate batching default is
retained.

Job **231421** repeats the paired benchmark at the toxicity production shape
(12 prompt tokens, 256 generated tokens/steps, 32-token blocks). Legacy BoN-4
generation takes 10.470 s (**2.28x** the 4.585-s baseline); active-row sampling
plus projection takes 9.034 s (**1.97x**, 1.16x faster). Peak allocation falls
from 21.53 to 15.74 GiB, and both the sampling-only and projection-enabled
temperature-zero identity checks pass. This remains a one-prompt runtime
benchmark, not a replacement for the 8,622-prompt result row.

The active-row sampler has the same per-row categorical distribution but a
different RNG layout, hence `control.bon_runtime_optimized=false` remains the
compatibility default pending fresh full metrics. The independent
`bon_reuse_selection_scores=true` path is exact and avoids rescoring the winner.
CPU distribution/selection tests, the old-path BoN golden leg, and a two-leg
four-prompt optimized GPU smoke are the acceptance gates; no 8,622-prompt run
was requested for this follow-up.

## Registered deviations & open items

1. bon_n3/n4 (Tier 1.3) and Dream finite-eta pair + Dream skip_safe (Tier 2)
   skipped/cancelled on user instruction (cost). Tier 1.3's n=2 point stands.
2. FO-linear Qwen 1.484–1.511 vs the registered "<= ~1.45" guide: marginally
   above, same collapse regime (disclosed above; kill-switch branch clearly
   not met).
3. eps=0.044 tie floor is polytope-calibrated; linear-head floor unmeasured.
4. Reward-free BoN-8 selection by linear head: prepared
   (`scripts/code/_bon_linear_select.py`) but cancelled by user; candidates +
   per-candidate rewards are stored in `bon_n8`, so it stays a ~30-min dev job
   if wanted.

## What this changes in the paper

- REDACT's mechanism claims survive head-swap unchanged (commit-time exact
  evaluation, shortlist KL anchor, saturation shape, FO collapse — all
  replicate under the linear head, on both backbones).
- The polytope is demoted per F.1's own decision rule: not merely matchable
  but outperformed ~2× by a logistic-linear head at equal cost. Sec. 4 stays
  audited on the polytope configuration (registered non-goal), but the
  method section's risk-head framing and the supp F.1 section need the swap
  results, and the frontier tables gain three strong reward-free points:
  linear K4 (5.80% @ 3.04x), linear K8 (3.94% @ 4.98x), linear+skip_safe
  (5.72% @ 1.55x), plus linear+BoN n=2 (2.15% @ 6.08x).
