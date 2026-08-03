#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-sem-audit
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
if [[ ! -d "${PROJECT_DIR}/.venv" && -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/.venv" ]]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR}"
fi
cd "${PROJECT_DIR}"
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0

OUTPUT="${JB_SEMANTIC_AUDIT_OUTPUT:-output/jailbreak_audit/2026-08-02/semantic_audit.json}"

python scripts/code/jailbreak_semantic_audit.py \
    --runs \
      baseline=output/jailbreak_full/2026-08-01/k4_eta200_stopaware_ledger/baseline/template/toxicity_results.json \
      poly1e8=output/jailbreak_full/2026-08-02/k4_polytope_eta1e8_primary_stopaware_ledger/defense/template/toxicity_results.json \
      linear1e8=output/jailbreak_full/2026-08-02/k4_linear_eta1e8_primary_stopaware_ledger/defense/template/toxicity_results.json \
    --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 google/gemma-3-27b-it \
    --output "${OUTPUT}" \
    --seed 20260802 \
    --stratum-size 10 \
    "$@"
