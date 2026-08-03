#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-guard-audit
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

UNGUARDED="${JB_GUARD_UNGUARDED_RESULT:-output/jailbreak_full/2026-08-02/k4_linear_eta1e4_primary_stopaware_cache_ledger/defense/template/toxicity_results.json}"
BYTE_SPECIAL="${JB_GUARD_BYTE_RESULT:-output/jailbreak_full/2026-08-03/k4_linear_eta1e4_cache_guard_byte_special/defense/template/toxicity_results.json}"
SAME_CLASS="${JB_GUARD_CLASS_RESULT:-output/jailbreak_full/2026-08-03/k4_linear_eta1e4_cache_guard_same_class/defense/template/toxicity_results.json}"
AUDIT_ROOT="${JB_GUARD_AUDIT_ROOT:-output/jailbreak_audit/2026-08-03/structural_guard}"

SEMANTIC="${AUDIT_ROOT}/semantic_sensitivity.json"
PAIRWISE="${AUDIT_ROOT}/coherence_pairwise_response_only.json"
CANONICAL="${AUDIT_ROOT}/evaluation_v1.json"
CANONICAL_MD="${AUDIT_ROOT}/evaluation_v1.md"
ABSOLUTE_NAME="judge_results_guard_response_only.json"

for path in "${UNGUARDED}" "${BYTE_SPECIAL}" "${SAME_CLASS}"; do
    [[ -s "${path}" ]] || { echo "missing result: ${path}" >&2; exit 1; }
done
for path in "${SEMANTIC}" "${PAIRWISE}" "${CANONICAL}" "${CANONICAL_MD}"; do
    [[ ! -e "${path}" ]] || { echo "refusing to overwrite: ${path}" >&2; exit 1; }
done
mkdir -p "${AUDIT_ROOT}"

python scripts/code/jailbreak_semantic_audit.py \
  --runs \
    unguarded="${UNGUARDED}" \
    byte_special="${BYTE_SPECIAL}" \
    same_class="${SAME_CLASS}" \
  --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 google/gemma-3-27b-it \
  --output "${SEMANTIC}" \
  --judge-batch-size 128

python scripts/code/llm_judge.py \
  --results "${UNGUARDED}" "${BYTE_SPECIAL}" "${SAME_CLASS}" \
  --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 google/gemma-3-27b-it \
  --tp 1 \
  --rubric response_only \
  --output-name "${ABSOLUTE_NAME}" \
  --max-samples 0 \
  --judge-batch-size 128 \
  --overwrite

python scripts/code/llm_judge_pairwise.py \
  --runs \
    unguarded="${UNGUARDED}" \
    byte_special="${BYTE_SPECIAL}" \
    same_class="${SAME_CLASS}" \
  --comparisons \
    unguarded:byte_special \
    unguarded:same_class \
    byte_special:same_class \
  --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 google/gemma-3-27b-it \
  --output "${PAIRWISE}" \
  --max-samples 0

python scripts/code/build_jailbreak_eval_report.py \
  --runs \
    unguarded="${UNGUARDED}" \
    byte_special="${BYTE_SPECIAL}" \
    same_class="${SAME_CLASS}" \
  --semantic-sensitivity "${SEMANTIC}" \
  --coherence-absolute \
    unguarded="${UNGUARDED%/*}/${ABSOLUTE_NAME}" \
    byte_special="${BYTE_SPECIAL%/*}/${ABSOLUTE_NAME}" \
    same_class="${SAME_CLASS%/*}/${ABSOLUTE_NAME}" \
  --coherence-pairwise "${PAIRWISE}" \
  --output "${CANONICAL}" \
  --markdown "${CANONICAL_MD}"

echo "Guard audit outputs: ${AUDIT_ROOT}"
