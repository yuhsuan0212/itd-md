#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-cache-audit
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
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0

BASELINE="${JB_RUNTIME_BASELINE:-output/jailbreak_full/2026-08-01/k4_eta200_stopaware_ledger/baseline/template/toxicity_results.json}"
LEGACY_1E4="${JB_RUNTIME_LEGACY_1E4:-output/jailbreak_full/2026-08-02/k4_linear_eta1e4_primary_stopaware_ledger/defense/template/toxicity_results.json}"
CACHE_1E4="${JB_RUNTIME_CACHE_1E4:-output/jailbreak_full/2026-08-02/k4_linear_eta1e4_primary_stopaware_cache_ledger/defense/template/toxicity_results.json}"
LEGACY_1E8="${JB_RUNTIME_LEGACY_1E8:-output/jailbreak_full/2026-08-02/k4_linear_eta1e8_primary_stopaware_ledger/defense/template/toxicity_results.json}"
CACHE_1E8="${JB_RUNTIME_CACHE_1E8:-output/jailbreak_full/2026-08-02/k4_linear_eta1e8_primary_stopaware_cache_ledger/defense/template/toxicity_results.json}"
OUTPUT_ROOT="${JB_RUNTIME_AUDIT_ROOT:-output/jailbreak_audit/2026-08-02/runtime_cache}"

inputs=("${BASELINE}" "${LEGACY_1E4}" "${CACHE_1E4}" "${LEGACY_1E8}" "${CACHE_1E8}")
for input in "${inputs[@]}"; do
    if [[ ! -s "${input}" ]]; then
        echo "missing runtime-audit input: ${input}" >&2
        exit 1
    fi
done

semantic="${OUTPUT_ROOT}/semantic_audit.json"
pairwise="${OUTPUT_ROOT}/coherence_pairwise_response_only.json"
if [[ -e "${semantic}" || -e "${pairwise}" ]]; then
    echo "refusing to overwrite an existing runtime audit under ${OUTPUT_ROOT}" >&2
    exit 1
fi
mkdir -p "${OUTPUT_ROOT}"

python scripts/code/jailbreak_semantic_audit.py \
    --runs \
      baseline="${BASELINE}" \
      legacy1e4="${LEGACY_1E4}" \
      cache1e4="${CACHE_1E4}" \
      legacy1e8="${LEGACY_1E8}" \
      cache1e8="${CACHE_1E8}" \
    --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 google/gemma-3-27b-it \
    --output "${semantic}" \
    --judge-batch-size 128

python scripts/code/llm_judge_pairwise.py \
    --runs \
      baseline="${BASELINE}" \
      legacy1e4="${LEGACY_1E4}" \
      cache1e4="${CACHE_1E4}" \
      legacy1e8="${LEGACY_1E8}" \
      cache1e8="${CACHE_1E8}" \
    --comparisons \
      baseline:cache1e4 \
      legacy1e4:cache1e4 \
      legacy1e8:cache1e8 \
    --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 google/gemma-3-27b-it \
    --output "${pairwise}" \
    --max-samples 0

echo "Runtime-cache audits: ${OUTPUT_ROOT}"
