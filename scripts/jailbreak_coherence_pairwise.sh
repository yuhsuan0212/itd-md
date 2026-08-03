#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-coh-pairwise
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

cd /work/kuanglong777/itd-md
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0

python scripts/code/llm_judge_pairwise.py \
  --runs \
    baseline=output/jailbreak_full/2026-08-01/k4_eta200_stopaware_ledger/baseline/template/toxicity_results.json \
    linear1e8=output/jailbreak_full/2026-08-02/k4_linear_eta1e8_primary_stopaware_ledger/defense/template/toxicity_results.json \
    poly1e8=output/jailbreak_full/2026-08-02/k4_polytope_eta1e8_primary_stopaware_ledger/defense/template/toxicity_results.json \
  --comparisons baseline:linear1e8 baseline:poly1e8 linear1e8:poly1e8 \
  --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 google/gemma-3-27b-it \
  --output output/jailbreak_audit/2026-08-02/coherence_pairwise_response_only.json \
  --max-samples 0
