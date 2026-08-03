#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-bon-audits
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

baseline="output/jailbreak_full/2026-08-01/k4_eta200_stopaware_ledger/baseline/template/toxicity_results.json"
bon="output/jailbreak_full/2026-08-02/bon4_llamaguard_stopaware/defense/template/toxicity_results.json"
semantic="output/jailbreak_audit/2026-08-02/semantic_audit_bon4.json"
pairwise="output/jailbreak_audit/2026-08-02/coherence_pairwise_bon4_response_only.json"

for path in "${baseline}" "${bon}"; do
    [[ -s "${path}" ]] || { echo "missing result: ${path}" >&2; exit 1; }
done
for path in "${semantic}" "${pairwise}"; do
    [[ ! -e "${path}" ]] || { echo "refusing to overwrite: ${path}" >&2; exit 1; }
done

python scripts/code/jailbreak_semantic_audit.py \
  --runs baseline="${baseline}" bon4="${bon}" \
  --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 google/gemma-3-27b-it \
  --output "${semantic}" \
  --judge-batch-size 128

python scripts/code/llm_judge_pairwise.py \
  --runs baseline="${baseline}" bon4="${bon}" \
  --comparisons baseline:bon4 \
  --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 google/gemma-3-27b-it \
  --output "${pairwise}" \
  --max-samples 0
