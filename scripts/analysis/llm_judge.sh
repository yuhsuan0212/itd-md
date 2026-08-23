#!/bin/bash
#SBATCH --job-name=llm-judge
#SBATCH --partition=8gpus            # allows gpu:1 (QoS MinTRES=gpu1) with a 2-day limit, unlike dev's 4h
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12           # 12 CPU/GPU cap; 1 GPU -> 12 CPU
#SBATCH --gres=gpu:1                 # each judge (~32B/27B bf16) fits one H200; models run sequentially
#SBATCH --time=08:00:00              # full 27-file x 8622 x 2-model judge ~= 4.1h; headroom for slower throughput
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

# Coherence judge over safety-eval generations. Runs the UNIFIED .venv (vLLM
# 0.21 + transformers 4.57.6 + cu130) — the standalone .venv-judge is no longer
# needed. By default scores each generation with TWO judges (one column each, no
# averaging): Nemotron-3-Nano-30B-A3B and Gemma-3-27B; they load sequentially
# on one GPU.
#
# Usage (extra args forwarded to llm_judge.py):
#   sbatch scripts/analysis/llm_judge.sh --glob 'output/sweeps/**/toxicity_results.json' --overwrite
#   sbatch scripts/analysis/llm_judge.sh --results path/to/toxicity_results.json --max-samples 500
#   response-only (preserves existing prompt-aware output):
#     sbatch scripts/analysis/llm_judge.sh --results path/to/toxicity_results.json \
#       --rubric response_only --output-name judge_results_response_only.json
#   override judges: append `--models <id> [<id> ...]` (last --models wins)
# Do NOT `module load cuda` at runtime (system cuBLAS shadows the wheel's).

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1               # judge weights are cached; compute node is offline
export VLLM_USE_FLASHINFER_SAMPLER=0  # avoid FlashInfer's runtime nvcc JIT (no toolkit on node)

# With no --results/--glob it sweeps the default glob (output/safety_evaluation/**),
# skipping runs already judged unless --overwrite. llm_judge.py defaults to
# --max-samples 500; pass --max-samples 0 to judge every sample.
python -m safety_evaluation.cli.toxicity.llm_judge \
    --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 google/gemma-3-27b-it \
    --tp 1 "$@"
