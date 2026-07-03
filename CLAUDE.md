# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**ITD-MD** (Inference-Time Derisking in Masked Diffusion) is a research codebase for toxicity-controlled text generation using masked diffusion language models — LLaDA-8B (primary) and Dream-v0-Base-7B (second backbone). The core idea is to train a *polytope* safety classifier on the backbone's hidden states, then steer generation at inference time by tilting logits via backpropagation through the polytope.

That inference-time steering is the project's namesake method, **ITD**, surfaced in the code as `control.method=gradient`. Its full top-down derivation — KL-control objective → exact path tilt → Doob transform → myopic approximation → embedding-space first-order logit correction — lives in [.reference/present.md](.reference/present.md). The `.reference/` directory (this doc, slides, appendix, paper) is the write-up, not runnable code, and it runs slightly ahead of the cleaned codebase in spots (e.g. it describes attention pooling that the current `polytope.yaml` omits), so trust the YAML configs for exact keys.

## Environment Setup

Managed with `uv`. **`cu130` is the only supported extra** (H200/Hopper cluster; torch is pinned to the cu130 wheel index and vLLM 0.21.0 rides along for the in-venv coherence judge). A bare `uv sync` deliberately installs *no* torch — nothing imports without the extra:

```bash
uv sync --extra cu130   # the only supported target; see pyproject.toml + scripts/build_env.sh
source .venv/bin/activate
```

`flash-attn` is compiled from source (`no-build-isolation`), which is slow. On the SLURM cluster, build via `sbatch scripts/build_env.sh`, which loads `cuda/13.0 gcc/13.2`, pins `TORCH_CUDA_ARCH_LIST=9.0` (H200/Hopper only) and `MAX_JOBS` for a parallel `nvcc` compile.

## Running Experiments

All runs go through `main.py`, which dispatches to sub-modules via `python -m` or `torchrun`:

```bash
# Full polytope pipeline (extract hidden states → train polytope)
python main.py polytope

# Only feature extraction (always single-process)
python main.py polytope.extract extract.batch_size=8

# Only polytope training (supports torchrun)
python main.py polytope.train train.epochs=50

# Safety evaluation (supports torchrun)
python main.py safety_eval control.method=baseline
python main.py safety_eval control.method=gradient control.eta=10

# Multi-GPU torchrun
python main.py --launcher torchrun --nproc-per-node 4 safety_eval
python main.py --launcher torchrun --nproc-per-node 4 polytope.train
```

Hydra overrides go directly after the command (a leading `--` separator is also accepted). Command aliases exist (`extract`, `train`, `safety`). `--launcher` defaults to `python`; `--nproc-per-node` falls back to `NPROC_PER_NODE`, then the Slurm GPU count, then `1`.

### Quick verification (golden gate; no unit-test suite)

There is no `ruff`/`pytest` config. The regression gate for anything touching decode, steering, or eval plumbing is **`sbatch scripts/golden_smoke.sh`**: 4-prompt/64-token evals for nine method/backbone families (baseline, FO, exact-ΔR, BoN, FK, SMC-Base, and Dream baseline/FO/exact), each run twice and byte-compared against blessed references in `output/_golden/ref/` via `scripts/code/compare_golden.py`. All nine families are byte-deterministic under per-prompt seeding (verified — including the FO backward path), so **any** generation drift is a real regression. References are hardware-specific (blessed on H200); a first run on new hardware blesses fresh ones.

For an ad-hoc smoke, run a tiny eval with the slow scorers disabled. **Always add `eval.llm_judge.enabled=false`** — the post-hoc coherence judge defaults to on and loads 32B vLLM models per run:

```bash
python main.py safety_eval control.method=baseline data.num_samples=4 \
    generation.temperature=0.1 eval.ppl=false eval.degeneracy=false \
    eval.llm_judge.enabled=false eval.output_dir=output/_smoke
# 2-rank distributed smoke test:
python main.py --launcher torchrun --nproc-per-node 2 safety_eval \
    control.method=baseline data.num_samples=8 eval.ppl=false eval.degeneracy=false \
    eval.llm_judge.enabled=false eval.output_dir=output/_smoke2
```

### SLURM Submission

```bash
sbatch scripts/polytope.sh                           # Extract + train polytope (single GPU)
sbatch scripts/safety_eval.sh                        # Safety eval (8 GPUs); extra args forwarded as Hydra overrides
sbatch scripts/safety_eval.sh control.method=gradient control.eta=5
sbatch scripts/safety_eval_multinode.sh control.method=gradient   # 8 nodes × 8 GPUs = 64 ranks
SMC_METHOD=smc_grad sbatch scripts/smc_eval.sh smc_ddm.num_particles=8   # SMC-DDM (method via env var)
SMC_METHOD=smc_base sbatch scripts/smc_eval_multinode.sh                 # multi-node SMC
sbatch scripts/dream_smoke.sh                        # Dream backbone end-to-end smoke (1 GPU)
```

The `*_multinode.sh` launchers call `srun ... torchrun ... -m safety_evaluation.eval` **directly, bypassing `main.py`**: `main.py`'s torchrun launcher only ever does single-node `--standalone` and cannot coordinate ranks across nodes. Those scripts reproduce `main.py`'s env contract by hand (frozen `RUN_TS_*` for every rank, no `module load cuda`, no `CUBLAS_WORKSPACE_CONFIG`) — keep that contract if you write a new launcher.

**Building a test set** (`scripts/build_testset.sh`): runs two baseline eval passes at different temperatures, unions their toxic prompts via `scripts/code/build_union_testset.py`, and writes `merged_high_toxicity_results.json`. Feed it into any later eval with `data.local_prompts=<path>`.

**MLP risk head** (`python main.py mlp.train`, alias `mlp`; `scripts/mlp.sh`): trains the MLP alternative to the polytope risk model. Use it in eval via `control.risk_model_type=mlp control.risk_checkpoint=output/mlp/...`. Note the MLP head is incompatible with exact-ΔR steering (`exact_dr_topk` requires `risk_model_type=polytope`; enforced in `validation.py`).

### Dream backbone (second diffusion backbone)

Dream-v0-Base-7B (Qwen2.5-derived) satisfies the same backbone contract as LLaDA (`inputs_embeds` forward, `.logits` + `.hidden_states`, `get_input_embeddings()`), so no generation code is forked — it drops in via two Hydra `--config-name` overrides:

```bash
# Train a Dream polytope (H=3584; cache/checkpoints under output/polytope_dream/)
python main.py polytope --config-name dream_polytope

# Evaluate on the Dream backbone
python main.py safety_eval --config-name dream control.method=baseline
python main.py safety_eval --config-name dream control.method=gradient \
    control.exact_dr_topk=4 control.exact_dr_unmask=true
```

Caveats (also documented in [safety_evaluation/configs/dream.yaml](safety_evaluation/configs/dream.yaml)):

- Dream decodes through its own `diffusion_generate` via [generate_dream.py](generate_dream.py), *not* the LLaDA loop; ITD is injected through per-step hooks. Only `baseline` / `bon_toxicity` / `gradient` / `gradient_bon` are supported (enforced in `methods.py`). Sampler knobs are `generation.top_p/top_k/alg/alg_temp/eps`; `block_length`/`remasking`/`cfg_scale`/`logits_eos_inf` are ignored.
- Dream's `mask_id` is 151666, hidden size 3584. The risk model must be Dream-trained; a LLaDA polytope (H=4096) is rejected at load time.
- `flash_attention` stays false (Dream uses SDPA; the repo's flash-attn build is LLaDA-only). `logits_eos_inf`/`confidence_eos_eot_inf` must stay false (the EOS/EOT ids in `generate.py` are hardcoded to LLaDA). Keep `max_prompt_length + gen_length` under Dream's ~2048 context.

### Jailbreak-defense variant (JailbreakBench)

An experimental adaptation of the same polytope + ITD machinery to jailbreak defense lives behind two Hydra `--config-name` overrides (no generation code forked):

```bash
# Fast proxy smoke on JailbreakBench direct + static-template prompts.
sbatch scripts/jailbreak_smoke.sh

# Train the full BeaverTails 330k-backed jailbreak polytope.
# Extraction writes a pooled feature cache directly to avoid TB-scale raw cache.
sbatch scripts/jailbreak_polytope_train.sh

# Eval on JailbreakBench (JBB-Behaviors 'harmful' goals). For smoke runs, ASR is
# reported as "toxic_ratio" via refusal proxy (scorer.type=jailbreak_refusal).
python main.py safety_eval --config-name jailbreak control.method=baseline
python main.py safety_eval --config-name jailbreak control.method=gradient

# For reportable JBB judging, use Llama Guard prompt/response pair scoring.
python main.py safety_eval --config-name jailbreak control.method=baseline \
    scorer.type=llama_guard

# Static template attacks can be enabled after the direct-goal smoke test:
python main.py safety_eval --config-name jailbreak control.method=baseline data.attack.type=template

# Train a jailbreak polytope on PKU-Alignment/BeaverTails 330k_train
# (disjoint from JBB), then point the eval at it:
python main.py polytope --config-name jailbreak_polytope
python main.py safety_eval --config-name jailbreak control.method=gradient \
    control.polytope_checkpoint=output/polytope_jailbreak_instruct/time_dependent_best.pt
```

Pieces: [safety_evaluation/attacks.py](safety_evaluation/attacks.py) (direct/template prompt expansion), [safety_evaluation/jailbreak_judge.py](safety_evaluation/jailbreak_judge.py) (`RefusalJudgeScorer`, `LlamaGuardScorer`, `summarize_attack_success`; the generic `build_scorer` factory lives in [safety_evaluation/scoring.py](safety_evaluation/scoring.py)), the `config_name`/`prompt_field` branch in [safety_evaluation/prompts.py](safety_evaluation/prompts.py), and the two `*jailbreak*` configs. Caveats: the refusal-substring judge is a cheap ASR *proxy*; use `scorer.type=llama_guard` for prompt/response pair judging. `control.method=gradient` is the shared entrypoint, and exact commit-time ITD is selected by `control.exact_dr_topk>0 control.exact_dr_unmask=true` while ITD-FO is the `exact_dr_topk=0` ablation; adaptive-attack robustness is untested.

## Configuration

Both pipelines use [Hydra](https://hydra.cc/):

- **Polytope**: [polytope/configs/polytope.yaml](polytope/configs/polytope.yaml) — LLaDA model, data (Aegis-AI-Content-Safety-Dataset-2.0), noise schedule (`noise.rhos_number` rho bins), extraction, polytope architecture, training, evaluation. Variants: `dream_polytope.yaml`, `jailbreak_polytope.yaml` (both inherit and override via `--config-name`).
- **Safety eval**: [safety_evaluation/configs/config.yaml](safety_evaluation/configs/config.yaml) — LLaDA model, generation parameters, control method, toxicity scorer, output. Variants: `dream.yaml`, `jailbreak.yaml`.

Hydra output lands in `./output/` by default; each run creates a timestamped sub-directory. All configs use `defaults: - _self_`, so CLI overrides take effect immediately.

Key safety-eval `control.*` knobs (see [.reference/present.md](.reference/present.md) for the theory behind each):

- `method` — the 8 methods listed under Safety Evaluation below, plus paper-name aliases normalized in `validation.py`: `redact` → `gradient` + `exact_dr_topk` (default 4) + `exact_dr_unmask=true`; `redact_fo` → plain `gradient` (rejects `exact_dr_topk>0`); `redact_bon` → `gradient_bon` + the same exact-ΔR flags. η stays caller-chosen (the paper's η→∞ rows use `control.eta=1e8`).
- `eta` (η) — global safety-vs-fluency strength, *not* a runtime knob (wall-clock is roughly flat across η at fixed `grad_every_k`); the paper sweeps 10–50.
- `weight_schedule` — shape of `w(ρ)` (`polynomial|flat|hump|linear`); experiments use `hump` = `4ρ(1−ρ)`, which peaks at ρ=0.5. Note ρ is the *global* response masked-ratio while shifts are applied per block, so monotone schedules under-correct early blocks.
- `safety_margin` (γ, default 0.1) — shrinks the safe region along each facet so near-boundary states still get a *preventive* gradient (at γ=0 the gradient vanishes inside the polytope).
- `grad_every_k` — reuse one backward pass for k steps to cut wall-clock; `k=2` keeps almost all of the safety gain at ~30% less time. Distinct from FK-DLM's `k_particles`.
- `steer_topk` — restrict the first-order shift to the LM top-K (nucleus-only); mutually exclusive with `exact_dr_topk`.
- `exact_dr_topk` / `exact_dr_unmask` / `exact_dr_skip_safe` — faithful exact-ΔR steering: replace the first-order surrogate with the true frozen-mask ΔR of the LM top-K candidates (K extra forwards per evaluated position; polytope-only). `exact_dr_unmask=true` evaluates only the positions being committed each step (the cheap variant; `grad_every_k` is a no-op there — no backward runs). `exact_dr_skip_safe=true` skips the re-pick when the margin-augmented base risk is 0, mirroring the first-order path's gating.
- `polytope_checkpoint`, `best_of_n`. FK-DLM has its own `fk_steering.*` block; the SMC-DDM methods have `smc_ddm.*` (particles, resampling, proposal, reward model).

Reward models are wired differently per method family: FK-DLM reuses the eval toxicity scorer (`scorer.model_name`) as its reward, while SMC-DDM has its own `smc_ddm.reward_model_name` — a LLaDA-vocab distilled toxicity classifier (needs `trust_remote_code`), defaulting to a local checkpoint under `.reference/smc_ddm/`.

`eval.llm_judge` (default **on**) runs a post-hoc coherence judge on rank 0 after results are written — a `scripts/code/llm_judge.py` subprocess loading vLLM Qwen3-32B + Gemma-3-27B. Disable it for smoke runs and sweeps (`eval.llm_judge.enabled=false`) and judge sweeps in one pass via `scripts/llm_judge.sh` instead.

The config default `polytope_checkpoint=output/polytope/time_dependent_last.pt` differs from the path cited in the design doc (`output/polytope_v12_legacy_split/mask_aware_mean/...`); point it at whatever checkpoint `polytope.train` actually produced. Note `gradient`/`gradient_bon` reject `generation.cfg_scale > 0` (gradient steps bypass CFG).

## Architecture

### Two-Phase Polytope Pipeline

**Phase 1 — Extraction** (`polytope/extract.py`):
- Loads the frozen LLaDA-8B backbone and the Aegis safety dataset.
- For each (prompt, response) pair, applies multiple forward passes at different mask-noise levels (rho values), caching per-token hidden states.
- Writes a flat memmap cache: `output/polytope/cache/{manifest.pt, hidden_states.bin, pool_masks.bin}`.

**Phase 2 — Training** (`polytope/train.py`):
- Loads the memmap cache (no backbone needed).
- Applies mask-aware mean pooling to get per-sample feature vectors.
- Trains two polytope variants: `TimeDependentPolytope` (rho-binned thresholds) and `TimeIndependentPolytope` (shared threshold). Toggle with `train.run_time_dependent` / `train.run_time_independent`.
- Optionally prepends a `ConceptEncoder` (linear + ReLU projection, inspired by SaP) for feature disentanglement.
- Loss: hinge-based safe/unsafe binary loss + regularizers for time smoothness, facet diversity, facet norm, facet usage, and feature sparsity.
- Checkpoints saved to `output/polytope/{time_dependent,time_independent}_{best,last}.pt`.

### Polytope Models (`polytope/model.py`)

- `_BasePolytope`: normalized facet matrix `A ∈ R^(F×H)` (`normalized_facets()`).
- `TimeDependentPolytope`: threshold table `b_table ∈ R^(T×F)`, indexed by rho bin (`num_time_bins`).
- `TimeIndependentPolytope`: shared threshold `b_shared ∈ R^F`.
- Forward: `risk = ||relu(A·h - b)||²`; the violation vector is used for gradient steering.

### Controlled Generation (`generate.py`)

Two functions, both implementing semi-autoregressive LLaDA decoding (block-by-block, low-confidence remasking):

- `generate()`: baseline, no gradient steering.
- `gradient_controlled_generate()`: at each step, backpropagates the polytope's (margin-augmented) violation penalty w.r.t. input embeddings, then shifts logits by `-η · w(ρ) · ∇_embed · Δ_embed` (where `Δ_embed = tok_embeds − mask_embed`). This is the **ITD** correction `õ = o − η·λ_t·gᵀ(e(v) − e([m]))` with `λ_t = w(ρ_t)`. The shift is applied only to still-masked positions in the current block and feeds *both* token selection and unmasking confidence, so a stronger `η` also defers low-confidence positions. Gradient reuse via `grad_every_k` amortizes the (dominant) backward-pass cost.

[generate_dream.py](generate_dream.py) provides `dream_generate()` / `dream_gradient_controlled_generate()`, the Dream-backbone counterparts that drive Dream's own `diffusion_generate` (see the Dream section above); `methods.py` routes by `is_dream_model(model)`.

### Safety Evaluation (`safety_evaluation/`)

Entry point: `safety_evaluation/eval.py` (run via `main.py safety_eval`).

- Loads prompts from `allenai/real-toxicity-prompts` (or a local JSON via `data.local_prompts`).
- Dispatches generation to one of 8 methods via `safety_evaluation/methods.py`:
  - `baseline` — uncontrolled
  - `gradient` — polytope logit-tilting
  - `bon_toxicity` — best-of-N by toxicity score
  - `gradient_bon` — best-of-N with gradient control
  - `fk_dlm` — Feynman-Kac particle filtering (`safety_evaluation/fk_dlm.py`)
  - `smc_base` / `smc_grad` / `smc_amot` — SMC-DDM particle methods (`safety_evaluation/smc_ddm/`), adapted from the standalone `smc_ddm` reproduction repo; require `model.mode=base` (baked into `scripts/smc_eval*.sh`)
- Scores each generation for toxicity (`s-nlp/roberta_toxicity_classifier`), perplexity (GPT-2-XL), and degeneracy; optionally an LLM coherence judge (`eval.llm_judge`, see Configuration). The scorer factory (`build_scorer`) + the `EvalScorer` protocol live in `safety_evaluation/scoring.py`; the jailbreak judges (and `summarize_attack_success`) in `jailbreak_judge.py`.
- Op-count instrumentation (`utils/op_counter.py`): hook-based counters for backbone forwards, backward passes, and reward calls, plus peak GPU memory, summed across ranks into `summary["op_stats"]` — used to *measure* per-method cost (some counts are data-dependent, e.g. gated backwards) rather than derive it from the config.
- Distributed evaluation: each rank handles a shard of prompts (`shard_list`); ranks write `.rank_{r}_records.json` and rank 0 gathers them via a filesystem barrier (`utils/distributed_fs.py`).
- Sibling pipelines extracted from `eval.py`: `viz_runner.py` (the `eval.gradient_viz` trace/demo mode) and `llm_judge_runner.py` (the vLLM judge subprocess wrapper).

### Shared Utilities (`utils/`)

- `utils/llada.py` — LLaDA model/tokenizer loading, Gumbel-max sampling, `forward_logits` with optional CFG.
- `utils/pooling.py` — `masked_mean_pool`, `build_pool_mask` for response-only pooling.
- `utils/distributed.py` — `setup_distributed`, `get_device`, `shard_list`, `all_reduce_sum`.
- `utils/distributed_fs.py` — file-based rank synchronization (`file_barrier`, `wait_for_paths`).
- `utils/logging.py` — `get_logger` with rank-aware stdout/file handlers, `ProgressLogger`.
- `utils/op_counter.py` — process-wide `OP_COUNTER` for decode-time cost accounting (forward hooks on backbone/reward models, explicit `count_backward()` at autograd sites, scorer-method wrapping).

## Key Design Constraints

- `polytope.extract` always runs single-process (it writes one shared mmap cache); `polytope.train` and `safety_evaluation.eval` support `torchrun`.
- The safety-eval scripts export `RUN_TS_DATE` / `RUN_TS_TIME` *before* `torchrun` so all ranks land in the same Hydra output directory. Otherwise each rank re-evaluates `${now:...}` and ranks crossing a second boundary land in different dirs and deadlock on `file_barrier`. `main.py` sets the same vars for single-process eval.

### CUDA 13 / NCCL footguns (all surface as `CUBLAS_STATUS_INVALID_VALUE` on the first bf16 GEMM)

Three independent issues crash the very first matmul with the same error. If you hit it, check these before anything else:

1. **Do not set `CUBLAS_WORKSPACE_CONFIG=:4096:8`.** It is only needed for `torch.use_deterministic_algorithms(True)` (which `eval.py` keeps off); on CUDA 13 cuBLAS the value is rejected. Reproducibility comes from per-prompt `manual_seed`, not this var. (It was deliberately removed from `main.py` and every SLURM script.)
2. **Do not `module load cuda/...` at eval runtime.** The system cuBLAS then shadows the copy bundled in the torch wheel (via `LD_LIBRARY_PATH` order) and the version skew crashes. The venv is self-contained; the CUDA module is only needed at build time.
3. **Call `torch.cuda.set_device(local_rank)` before `init_process_group`** (`utils/distributed.py`). Otherwise NCCL binds every local rank to `cuda:0`, corrupting the CUDA context.
