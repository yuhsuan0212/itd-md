# REDACT — Risk-Evaluated Decoding At Commit-Time

**ITD-MD** is the research codebase behind *REDACT*: toxicity-controlled text
generation for masked diffusion language models — **LLaDA-8B-Base** (primary)
and **Dream-v0-Base-7B** (replication backbone). A noise-conditioned *polytope*
risk model is trained on the frozen backbone's hidden states; at decode time,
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
# Train the risk model (extract hidden states -> train polytope)
python main.py polytope

# Evaluate (defaults to LLaDA + RealToxicityPrompts)
python main.py safety_eval control.method=baseline
python main.py safety_eval control.method=redact control.eta=1e8
python main.py safety_eval control.method=redact_fo control.eta=50 control.grad_every_k=3

# Multi-GPU (single node)
python main.py --launcher torchrun --nproc-per-node 8 safety_eval control.method=redact

# Dream backbone (needs a Dream-trained polytope: `python main.py polytope --config-name dream_polytope`)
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
- Coherence judging: `scripts/llm_judge.sh` (vLLM Qwen3-32B + Gemma-3-27B).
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
| `polytope/` | risk-model pipeline: extract hidden-state cache → train polytope (`--config-name dream_polytope` / `jailbreak_polytope` variants) |
| `mlp/` | MLP risk-head ablation (same cache/pooling/labels/split as the polytope) |
| `safety_evaluation/` | eval pipeline: prompts → attacks (jailbreak variant) → generation dispatch → scorers (`scoring.py`) → distributed gather → results + judges; `fk_dlm.py`, `smc_ddm/` reproductions; `viz_runner.py` gradient-trace demo pipeline |
| `utils/` | model loading, pooling, distributed + file-barrier helpers, op counters, logging |
| `scripts/` | SLURM launchers + `scripts/code/` analysis tools (underscore-prefixed = ignored scratch) |
| `demo/gradient-logits/` | self-contained HTML visualization of one steering trace (provenance in its README) |
| `.reference/` | write-ups, slides, paper sources (gitignored except the jailbreak log) |

## Experimental: jailbreak defense

The same polytope+steering machinery adapted to JailbreakBench lives behind
`--config-name jailbreak` / `--config-name jailbreak_polytope` (train on
BeaverTails, judge with Llama Guard via `scorer.type=llama_guard`). Untested
against adaptive attacks; see `JAILBREAK_PLAN.md` and CLAUDE.md for status.

## MLP risk head

```bash
python main.py mlp.train
python main.py safety_eval control.risk_model_type=mlp \
    control.risk_checkpoint=output/mlp/time_dependent_mlp_best.pt
```

Note: exact-ΔR steering (`exact_dr_topk>0`) requires `risk_model_type=polytope`.
