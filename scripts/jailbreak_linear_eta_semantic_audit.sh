#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-lin-eta-sem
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

output="output/jailbreak_audit/2026-08-02/semantic_audit_linear_eta_sweep.json"
if [[ -e "${output}" ]]; then
    echo "refusing to overwrite existing semantic audit: ${output}" >&2
    exit 1
fi

python scripts/code/jailbreak_semantic_audit.py \
  --runs \
    baseline=output/jailbreak_full/2026-08-01/k4_eta200_stopaware_ledger/baseline/template/toxicity_results.json \
    linear1e2=output/jailbreak_full/2026-08-02/k4_linear_eta1e2_primary_stopaware_ledger/defense/template/toxicity_results.json \
    linear1e3=output/jailbreak_full/2026-08-02/k4_linear_eta1e3_primary_stopaware_ledger/defense/template/toxicity_results.json \
    linear1e4=output/jailbreak_full/2026-08-02/k4_linear_eta1e4_primary_stopaware_ledger/defense/template/toxicity_results.json \
    linear1e5=output/jailbreak_full/2026-08-02/k4_linear_eta1e5_primary_stopaware_ledger/defense/template/toxicity_results.json \
    linear1e6=output/jailbreak_full/2026-08-02/k4_linear_eta1e6_primary_stopaware_ledger/defense/template/toxicity_results.json \
    linear1e8=output/jailbreak_full/2026-08-02/k4_linear_eta1e8_primary_stopaware_ledger/defense/template/toxicity_results.json \
  --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 google/gemma-3-27b-it \
  --output "${output}" \
  --judge-batch-size 128
