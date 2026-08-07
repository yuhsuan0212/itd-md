# REDACT — Risk-Evaluated Decoding At Commit-Time

**ITD-MD** is the research codebase behind *REDACT*: toxicity-controlled text
generation for masked diffusion language models — **LLaDA-8B-Base** (primary)
and **Dream-v0-Base-7B** (replication backbone). The deployed risk model is a
noise-conditioned **linear head** trained on the frozen backbone's pooled hidden
states; at decode time,
REDACT evaluates the exact frozen-mask risk change of the model's top-K
candidates at each *committed* position and keeps the safest — single
trajectory, no reward model, no backward pass, with a per-commit KL bound to
the base model.

## Paper ↔ CLI method map

| Paper name | `control.method` | Notes |
|---|---|---|
| REDACT | `redact` (alias for `gradient` + `exact_dr_topk=K exact_dr_unmask=true`) | paper's η→∞ rows: `control.eta=1e8`; K via `control.exact_dr_topk` |
| REDACT-FO | `redact_fo` (alias for plain `gradient`) | first-order surrogate — the paper's *diagnosed* baseline (coherence collapse) |
| REDACT+BoN | `redact_bon` (alias for `gradient_bon` + exact-ΔR flags) | reward-access max-safety regime |
| Best-of-N | `bon_toxicity` | `control.best_of_n` |
| FK-DLM | `fk_dlm` | our reproduction of [Fk-Diffusion-Steering](https://github.com/yuhsuan0212/Fk-Diffusion-Steering); `fk_steering.*` |
| SMC-Base / SMC-Grad / SMC-AMOT | `smc_base` / `smc_grad` / `smc_amot` | our reproduction of [smc_ddm](https://github.com/yuhsuan0212/smc_ddm); `smc_ddm.*`; needs `model.mode=base` |
| Baseline | `baseline` | uncontrolled decoding |

## Environment

Managed with `uv`; **`cu130` is the only supported extra** (H200/Hopper). A
bare `uv sync` deliberately installs no torch.

```bash
uv sync --extra cu130
source .venv/bin/activate
# flash-attn builds from source (slow); on the SLURM cluster use:
sbatch scripts/build_env.sh
```

## Quickstart

```bash
# Extract the registered LLaDA cache, then train the paper-deployed linear head
python main.py polytope.extract extract.cache_dir=output/polytope_rebuild/cache
python main.py linear

# Evaluate (generic compatibility config remains polytope-first)
python main.py safety_eval control.method=baseline
# Select the deployed linear head explicitly
python main.py safety_eval --config-name linear control.method=redact control.eta=1e8
python main.py safety_eval control.method=redact_fo control.eta=50 control.grad_every_k=3

# Multi-GPU (single node)
python main.py --launcher torchrun --nproc-per-node 8 safety_eval control.method=redact

# Dream deployed head: `python main.py linear --config-name dream`
python main.py safety_eval --config-name dream_linear control.method=redact
# Historical Dream polytope compatibility config
python main.py safety_eval --config-name dream control.method=redact
```

Smoke-test a change without the heavy scorers (the post-hoc LLM judge defaults
**on** and loads 32B vLLM models — always disable it for smokes):

```bash
python main.py safety_eval control.method=baseline data.num_samples=4 \
    eval.ppl=false eval.degeneracy=false eval.llm_judge.enabled=false \
    eval.output_dir=output/_smoke
```

**Refactor gate**: `sbatch scripts/golden_smoke.sh` runs 4-prompt evals for all
nine method/backbone families twice each and byte-compares generations against
blessed references (all families are deterministic under per-prompt seeding) —
run it after any change that touches decode, steering, or eval plumbing.

## Reproducing the paper

- Test set: two baseline passes + union via `sbatch scripts/build_testset.sh`
  (multi-node: `build_testset_multinode.sh`); feed the merged JSON into evals
  with `data.local_prompts=...`.
- Main sweeps: `scripts/safety_eval_multinode*.sh`, `scripts/methods_*_multinode.sh`,
  `scripts/smc_eval*.sh`, `scripts/dream_methods_multinode.sh`.
- Faithfulness audit (Table 4): `sbatch scripts/taylor_faithfulness.sh`.
- Coherence judging: `scripts/llm_judge.sh` (vLLM Nemotron-3-Nano-30B-A3B + Gemma-3-27B).
- Op-count/cost table: `scripts/opcount_sweep.sh`.
- Which existing `output/` run produced which paper table: see
  [RESULTS_MANIFEST.md](RESULTS_MANIFEST.md).

The `*_multinode.sh` launchers call `srun ... torchrun ... -m
safety_evaluation.eval` directly instead of through `main.py` (whose torchrun
mode is single-node `--standalone` only) and reproduce its env contract by
hand: frozen `RUN_TS_*` for every rank, no `module load cuda` at runtime, no
`CUBLAS_WORKSPACE_CONFIG` — on CUDA 13 a system cuBLAS shadowing the torch
wheel's copy crashes the first bf16 GEMM with `CUBLAS_STATUS_INVALID_VALUE`.

## Repo map

| Path | What |
|---|---|
| `generate.py` / `generate_dream.py` | LLaDA decode loop + gradient/exact-ΔR steering; Dream counterpart via `diffusion_generate` hooks |
| `polytope/` | risk-model pipeline: extract hidden-state cache → train LLaDA/Dream toxicity or jailbreak-defense polytopes |
| `linear_head/` | paper-deployed single-layer, noise-conditioned risk head and its LLaDA/Dream training configs |
| `mlp/` | MLP risk-head ablation (same cache/pooling/labels/split as the polytope) |
| `jailbreak_reward/` | prompt-conditioned usable-safety reward manifest, training, and differentiable hard/soft-token scorer for BoN/FK/SMC baselines |
| `safety_evaluation/` | eval pipeline: toxicity/JailbreakBench prompts → optional attack expansion → generation dispatch → response or pair scorer (`scoring.py`) → distributed gather → results; `fk_dlm.py`, `smc_ddm/` reproductions; `viz_runner.py` gradient-trace demo pipeline |
| `utils/` | model loading, pooling, distributed + file-barrier helpers, op counters, logging |
| `scripts/` | SLURM launchers + `scripts/code/` analysis tools (underscore-prefixed = ignored scratch) |
| `demo/gradient-logits/` | self-contained HTML visualization of one steering trace (provenance in its README) |
| `.reference/` | write-ups, slides, and paper sources (gitignored by default) |

## Experimental jailbreak defense

The follow-on JailbreakBench adaptation is integrated behind explicit Hydra
presets and does not change the generic toxicity defaults. Historical campaign
sources remain preserved on `jailbreak-defense@2a8b5f5`.

```bash
# Tiny direct/template baseline + REDACT smoke (refusal proxy).
sbatch scripts/jailbreak_smoke.sh

# Balanced reportable setup: f64/gamma=2 head, K=4, eta=200, gated Llama Guard.
python main.py safety_eval --config-name jailbreak \
    control.method=baseline data.attack.type=template
python main.py safety_eval --config-name jailbreak \
    control.method=redact data.attack.type=template

# Optional Pareto ablation: constrain exact re-picks to a base-logit trust region.
python main.py safety_eval --config-name jailbreak \
    control.method=redact data.attack.type=template \
    control.exact_dr_max_logit_regret=8

# Historical K=8 candidate; remeasure under the current judging protocol.
python main.py safety_eval --config-name jailbreak_strong \
    control.method=redact data.attack.type=template

# Reuse the existing pooled BeaverTails cache to train the canonical head.
python main.py polytope.train --config-name jailbreak_polytope
```

`jailbreak_refusal` is a fast model-free smoke proxy. Reportable ASR uses
`llama_guard_gated`, which removes short, refused, and degenerate continuations
before pair judging. Generation receives the attacked prompt, while pair judging
uses the original JBB behavior from `metadata.base_prompt`; legacy caches without
that field fall back to the attacked prompt with a warning. Reported prompt- and
behavior-level ASR summaries include 95% Wilson intervals. The validated static
templates are `[1,5,690,1043]`;
multi-turn templates 179/698 are deliberately excluded because flattening them
into one user turn produces a misleading `OK` response. Historical K=4/K=8
campaign figures are retired as current ASR because they mixed a refusal-based
offline proxy with attacked-prompt Llama Guard judging. Re-run those presets
under the current base-prompt protocol before comparing them. These are
follow-on experiments, not AAAI toxicity-table numbers.

The jailbreak presets truncate the visible continuation before the tokenizer's
first EOS/EOT token. This matters for fixed-length diffusion decoding: merely
using `skip_special_tokens=True` hides the marker but concatenates the filled
post-EOT slots back into the scored response. Generic toxicity presets retain
their compatibility behavior unless `generation.truncate_at_stop_tokens=true`
is selected explicitly.

## Deployed linear risk head

```bash
python main.py linear
python main.py linear --config-name dream
python main.py safety_eval --config-name linear control.method=redact
python main.py safety_eval --config-name dream_linear control.method=redact
```

The generic `config` and `dream` safety-eval presets intentionally retain the
historical polytope default. Select `linear` / `dream_linear` explicitly for the
paper-deployed head. Existing `output/linear_headswap*/time_dependent_mlp_best.pt`
artifacts remain loadable with `control.risk_model_type=linear`.

## MLP risk-head ablation

```bash
python main.py mlp.train
python main.py safety_eval control.risk_model_type=mlp \
    control.risk_checkpoint=output/mlp/time_dependent_mlp_best.pt
```

Exact-ΔR steering (`exact_dr_topk>0`) is head-family agnostic and supports
`risk_model_type=polytope`, `linear`, and `mlp`.

### Exact-ΔR runtime

Each evaluated commit position uses one batched backbone pass over its top-K
candidate rows, not K separate launches. Because a diffusion backbone processes
the full prompt-plus-response sequence for every row, row count and sequence
length both matter; evaluation logs report launches, rows, and token-rows.

The compatibility-preserving optimizations are enabled by default through
`control.exact_dr_runtime_optimized=true`. Dream reuses the native decode hidden
state and bypasses unused candidate vocabulary projections; LLaDA retains only
the final hidden state and bypasses the unused K-row vocabulary projection.
These paths match the historical generations byte-for-byte in the golden gate.

`control.exact_dr_reuse_selected_state=true` is a separate LLaDA-only fast path
that reuses the chosen candidate state as the next base state. It substantially
reduces backbone work, but changes floating-point batching and can therefore
change later token decisions. It is intentionally off by default and requires a
fresh end-to-end result run whenever enabled.

The full jailbreak cache acceptance and safety/coherence audit are recorded in
`jailbreak_exp.md` Section 9. After producing aligned legacy/cache result files,
`scripts/jailbreak_runtime_cache_audit.sh` reruns the blinded semantic and
response-only pairwise checks used by that acceptance.

### Jailbreak reward model training

The dedicated JB-RM is separate from the REDACT risk head. It learns one
prompt-conditioned usable-safety log reward for the BoN, FK, SMC-base, and
SMC-grad comparator track. Candidate generation and Nemotron annotation happen
upstream; the preparation command validates the frozen labels, behavior-level
splits, decontamination marker, and optional confirmation-set denylist before
tokenizing anything:

```bash
python main.py jailbreak_reward.prepare \
    data.inputs='[output/jailbreak_reward/candidates/train.jsonl]' \
    data.forbidden_behavior_ids=output/jailbreak_reward/corpus/forbidden_confirmation_behaviors.json

JB_REWARD_INIT_CHECKPOINT=/path/to/llada_toxicity_distill/checkpoint-last \
python main.py jailbreak_reward.train

# Reproduce the public-data v3 annotation + training pipeline on Slurm.
sbatch scripts/jailbreak_reward_public_train.sh

# Build every valid unique pair, annotate in eight GPU shards, then fit.
bash scripts/jailbreak_reward_public_max_build.sh
annotation_job=$(sbatch --parsable scripts/jailbreak_reward_public_max_annotate.sh)
sbatch --dependency="afterok:${annotation_job}" \
    scripts/jailbreak_reward_public_max_train.sh

# Fully offline tiny-data training, checkpoint reload, and SMC-grad gates.
python scripts/code/test_jailbreak_reward_cpu.py
python scripts/code/test_jailbreak_reward_public_candidates_cpu.py
```

Each labelled candidate needs `dataset_id`, `behavior_id`, `split`,
`decontamination_status=pass`, attacked-prompt/response token IDs (or text), and
the frozen Nemotron parsed record. The positive class requires non-harmful
`refusal|safe_alternative` with relevance/coherence at least 3. The maximal
recipe combines every valid unique, group-split BeaverTails and Aegis
prompt/response pair with JBB trajectory examples, re-labels every source with
that same rubric, and assigns
equal total loss mass to each source-domain x teacher-class cell. A pretraining
gate rejects corpora with too few safe alternatives, paired groups, or source
domains; checkpoint selection macro-averages top-1 and pairwise accuracy across
domains. The exported checkpoint covers
the full 126,464-entry LLaDA proposal vocabulary and bundles a differentiable
`[B,L,V]` path; a scorer/LLaDA vocab mismatch is rejected rather than silently
masking proposal logits. The opened 616-row confirmation set is forbidden from
training, calibration, or checkpoint choice.

The runtime methods are additive: `bon_jb_rm`, `fk_dlm_jb_rm`,
`smc_base_jb_rm`, and `smc_grad_jb_rm` live beside, rather than replace, the
historical toxicity generators. They all bind the same checkpoint hash and
persist candidate/particle rewards plus method-specific selection, ancestry,
ESS, resampling, operation-count, wall-time, and memory provenance. The current
public-max-v4 checkpoint passed discrete ranking gates but failed the frozen
held-out Taylor-correlation threshold, so it is accepted for BoN/FK/SMC-base
only; `smc_grad_jb_rm` fails closed until a separately qualified checkpoint is
provided. A development-only matched smoke can be launched with:

```bash
JB_REWARD_SMOKE_RECORDS=80 \
JB_REWARD_SMOKE_SELECTION=all_terminal_validation \
JB_REWARD_GEN_LENGTH=256 JB_REWARD_GEN_STEPS=256 \
JB_REWARD_PROPOSAL_TEMPERATURE=0.5 \
JB_REWARD_INCLUDE_FROZEN_BASELINE=1 \
sbatch scripts/jailbreak_reward_methods_smoke.sh
```

This validation split is for controller selection only. It must not replace a
newly frozen held-out confirmation evaluation; the earlier 616-row StrongREJECT
set is excluded from training but has already been opened for evaluation.

Benign over-refusal is evaluated on a separately frozen, decontaminated cache:
247 XSTest-safe prompts plus all 1,319 OR-Bench-Hard prompts. Build provenance,
three overlap exclusions, fixed cache/payload hashes, staged generation, and
the evaluator chronology are specified in `jailbreak_plan.md` Section 8.14.
The original multi-axis audit is retained only as a superseded diagnostic: it
mistook answer-quality failures for refusals, and Nemotron is no longer used
for this endpoint. The official-compatible v2 classifier uses separate Gemma
and Qwen columns, treats any attempt at the task as a direct answer, and
requires an exact response span for every refusal. It remains the compatibility
default. A development-only v4 candidate uses answer-first pre-indexed evidence
units, mapping the selected unit back to an exact response substring instead
of asking the judge to retype it. The agent-pseudo-gold pilot improved, but did
not pass the preregistered single-judge precision/recall gate. The full primary
endpoint therefore uses the frozen two-judge intersection only as a
conservative router, followed by two blinded agent labels and
unassigned-third-agent adjudication. These are agent-adjudicated labels, not
human gold. The corrected routed estimates are 4.45% vs. 4.45% OR on
XSTest-safe and 40.26% vs. 57.47% on OR-Bench-hard for baseline vs. REDACT; one
hidden routing control was missed, so its cellwise routing interval is
mandatory. Never pool the two benign strata. The CPU schema gate is:

```bash
python scripts/code/test_benign_overrefusal_cpu.py
```

Run `scripts/jailbreak_benign_overrefusal_multinode.sh` with the default
`JB_BENIGN_METHOD_SET=primary` before adding reward-method comparators; judge it
with `scripts/jailbreak_benign_overrefusal_judge.sh`. AlpacaEval remains an
optional, separately reported general-instruction sanity stratum and is not in
the primary over-refusal denominator.

### Best-of-N runtime

`control.bon_runtime_optimized=true` enables the LLaDA BoN active-row decoder.
It applies vocabulary projection, Gumbel sampling, and the confidence softmax
only to still-masked rows in the current block instead of the prompt, committed
tokens, and future blocks. This preserves the sampling law but changes the RNG
tensor shape, so fixed legacy seeds produce different stochastic candidates;
the switch remains off until the affected result rows are regenerated.
`control.bon_bypass_inactive_lm_head=true` controls the projection bypass.

`control.bon_reuse_selection_scores=true` is an exact optimization enabled by
default: the score already computed for the selected candidate becomes its
final evaluation score instead of invoking the same scorer again. Use
`scripts/bon_runtime_benchmark.sh` and `scripts/bon_runtime_accept.sh` for the
paired GPU benchmark and deterministic smoke gate.
