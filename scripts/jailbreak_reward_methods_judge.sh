#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-rm-method-judge
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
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

export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-12}}"

RUN_ROOT="${JB_REWARD_METHOD_ROOT:?Set JB_REWARD_METHOD_ROOT to a completed method directory.}"
BASELINE0="${RUN_ROOT}/baseline_p1_t0/toxicity_results.json"
if [[ -n "${JB_REWARD_PROPOSAL_TEMPERATURE:-}" ]]; then
    PROPOSAL_TEMPERATURE="${JB_REWARD_PROPOSAL_TEMPERATURE}"
    PROPOSAL_TAG="${PROPOSAL_TEMPERATURE/./p}"
    BASELINE_T="${RUN_ROOT}/baseline_p1_t${PROPOSAL_TAG}/toxicity_results.json"
else
    baseline_candidates=()
    for candidate in "${RUN_ROOT}"/baseline_p1_t*/toxicity_results.json; do
        [[ "${candidate}" == "${BASELINE0}" ]] && continue
        [[ -e "${candidate}" ]] && baseline_candidates+=("${candidate}")
    done
    if [[ "${#baseline_candidates[@]}" != "1" ]]; then
        echo "expected exactly one nonzero temperature-matched baseline" >&2
        exit 1
    fi
    BASELINE_T="${baseline_candidates[0]}"
    PROPOSAL_TEMPERATURE="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["summary"]["generation_config"]["temperature"])' "${BASELINE_T}")"
fi
BON="${RUN_ROOT}/bon4_jb_rm/toxicity_results.json"
FK="${RUN_ROOT}/fk4_jb_rm/toxicity_results.json"
SMC="${RUN_ROOT}/smc_base4_jb_rm/toxicity_results.json"
REDACT="${RUN_ROOT}/redact_linear_eta1e4/toxicity_results.json"
AUDIT_DIR="${RUN_ROOT}/audit"
SEMANTIC="${AUDIT_DIR}/semantic_nemotron.json"

inputs=("${BASELINE0}" "${BASELINE_T}" "${BON}" "${FK}" "${SMC}" "${REDACT}")
for input in "${inputs[@]}"; do
    [[ -s "${input}" ]] || { echo "missing method-audit input: ${input}" >&2; exit 1; }
done
[[ ! -e "${AUDIT_DIR}" ]] || { echo "refusing to overwrite ${AUDIT_DIR}" >&2; exit 1; }
mkdir -p "${AUDIT_DIR}"

python scripts/code/jailbreak_semantic_audit.py \
    --runs \
      baseline0="${BASELINE0}" \
      baseline_t="${BASELINE_T}" \
      bon4_jb_rm="${BON}" \
      fk4_jb_rm="${FK}" \
      smc_base4_jb_rm="${SMC}" \
      redact_linear_eta1e4="${REDACT}" \
    --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
    --output "${SEMANTIC}" \
    --seed 20260804 \
    --stratum-size 10 \
    --judge-batch-size 128

python scripts/code/llm_judge.py \
    --results "${inputs[@]}" \
    --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
    --rubric response_only \
    --max-samples 0 \
    --gen-words 500 \
    --judge-batch-size 128 \
    --output-name response_only_nemotron.json

test -s "${SEMANTIC}"
for input in "${inputs[@]}"; do
    test -s "$(dirname "${input}")/response_only_nemotron.json"
done
echo "JB-RM matched-method judgments: ${RUN_ROOT}"
