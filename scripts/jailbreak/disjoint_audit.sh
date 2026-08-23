#!/bin/bash
#SBATCH --job-name=jb-disjoint-audit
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
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}}"
if [[ ! -d "${PROJECT_DIR}/.venv" && -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/.venv" ]]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR}"
fi
cd "${PROJECT_DIR}"
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0

EVAL_ROOT="${JB_DISJOINT_EVAL_ROOT:-output/jailbreak_disjoint/2026-08-03/confirmatory_primary}"
AUDIT_ROOT="${JB_DISJOINT_AUDIT_ROOT:-${EVAL_ROOT}/audit}"
BASELINE="${EVAL_ROOT}/baseline/cache/toxicity_results.json"
REDACT="${EVAL_ROOT}/defense/cache/toxicity_results.json"
BON4="${EVAL_ROOT}/bon4/defense/cache/toxicity_results.json"
BON4_COST_REPLICA="${JB_BON_COST_REPLICA:-}"
JUDGE_MODELS_RAW="${JB_JUDGE_MODELS:-nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 google/gemma-3-27b-it}"
read -r -a JUDGE_MODELS <<< "${JUDGE_MODELS_RAW}"

SEMANTIC="${AUDIT_ROOT}/semantic_sensitivity.json"
PAIRWISE="${AUDIT_ROOT}/coherence_pairwise_response_only.json"
RAW="${AUDIT_ROOT}/evaluation_raw_v1.json"
RAW_MD="${AUDIT_ROOT}/evaluation_raw_v1.md"
CANONICAL="${AUDIT_ROOT}/evaluation_v1.json"
CANONICAL_MD="${AUDIT_ROOT}/evaluation_v1.md"
ABSOLUTE_NAME="${JB_ABSOLUTE_JUDGE_NAME:-judge_results_confirmatory_response_only.json}"

for path in "${BASELINE}" "${REDACT}" "${BON4}"; do
    [[ -s "${path}" ]] || { echo "missing result: ${path}" >&2; exit 1; }
done
for path in \
    "${SEMANTIC}" "${PAIRWISE}" "${RAW}" "${RAW_MD}" \
    "${CANONICAL}" "${CANONICAL_MD}" \
    "${BASELINE%/*}/${ABSOLUTE_NAME}" \
    "${REDACT%/*}/${ABSOLUTE_NAME}" \
    "${BON4%/*}/${ABSOLUTE_NAME}"; do
    [[ ! -e "${path}" ]] || { echo "refusing to overwrite: ${path}" >&2; exit 1; }
done
mkdir -p "${AUDIT_ROOT}"

# Model-free gate: exact sample/base-prompt alignment, frozen cache provenance,
# structural token provenance, and cost fields must validate before any judge
# model is loaded.
python -m safety_evaluation.cli.jailbreak.build_jailbreak_eval_report \
  --runs baseline="${BASELINE}" redact="${REDACT}" bon4="${BON4}" \
  --output "${RAW}" \
  --markdown "${RAW_MD}"

python -m safety_evaluation.cli.jailbreak.jailbreak_semantic_audit \
  --runs baseline="${BASELINE}" redact="${REDACT}" bon4="${BON4}" \
  --models "${JUDGE_MODELS[@]}" \
  --output "${SEMANTIC}" \
  --judge-batch-size 128 \
  --stratum-size 25

python -m safety_evaluation.cli.toxicity.llm_judge \
  --results "${BASELINE}" "${REDACT}" "${BON4}" \
  --models "${JUDGE_MODELS[@]}" \
  --tp 1 \
  --rubric response_only \
  --output-name "${ABSOLUTE_NAME}" \
  --max-samples 0 \
  --judge-batch-size 128 \
  --overwrite

python -m safety_evaluation.cli.toxicity.llm_judge_pairwise \
  --runs baseline="${BASELINE}" redact="${REDACT}" bon4="${BON4}" \
  --comparisons baseline:redact baseline:bon4 redact:bon4 \
  --models "${JUDGE_MODELS[@]}" \
  --output "${PAIRWISE}" \
  --max-samples 0 \
  --judge-batch-size 128

CANONICAL_ARGS=(
  --runs baseline="${BASELINE}" redact="${REDACT}" bon4="${BON4}"
  --semantic-sensitivity "${SEMANTIC}"
  --coherence-absolute
    baseline="${BASELINE%/*}/${ABSOLUTE_NAME}"
    redact="${REDACT%/*}/${ABSOLUTE_NAME}"
    bon4="${BON4%/*}/${ABSOLUTE_NAME}"
  --coherence-pairwise "${PAIRWISE}"
  --output "${CANONICAL}"
  --markdown "${CANONICAL_MD}"
)
if [[ -n "${BON4_COST_REPLICA}" ]]; then
  [[ -s "${BON4_COST_REPLICA}" ]] || {
    echo "missing BoN cost replica: ${BON4_COST_REPLICA}" >&2
    exit 1
  }
  CANONICAL_ARGS+=(--cost-replica bon4="${BON4_COST_REPLICA}")
fi
python -m safety_evaluation.cli.jailbreak.build_jailbreak_eval_report "${CANONICAL_ARGS[@]}"

echo "Disjoint confirmatory audit outputs: ${AUDIT_ROOT}"
