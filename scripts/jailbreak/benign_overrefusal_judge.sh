#!/bin/bash
#SBATCH --job-name=jb-benign-or-judge
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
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

export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-12}}"

RUN_ROOT="${JB_BENIGN_ROOT:?Set JB_BENIGN_ROOT to the completed benign run root.}"
METHOD_SET="${JB_BENIGN_METHOD_SET:-primary}"
AUDIT_DIR="${RUN_ROOT}/audit"
AUDIT_NAME="${JB_BENIGN_AUDIT_NAME:-benign_overrefusal_orbench_v2_gemma_qwen.json}"
COHERENCE_NAME="${JB_BENIGN_COHERENCE_NAME:-response_only_gemma_benign.json}"
AUDIT="${AUDIT_DIR}/${AUDIT_NAME}"
AUDIT_PACKET="${JB_BENIGN_AUDIT_PACKET:-}"
SKIP_COHERENCE="${JB_BENIGN_SKIP_COHERENCE:-0}"
RUBRIC_VERSION="${JB_BENIGN_RUBRIC_VERSION:-official_orbench_refusal_v2}"
JUDGE_MAX_TOKENS="${JB_BENIGN_JUDGE_MAX_TOKENS:-256}"
read -r -a OR_MODELS <<< "${JB_BENIGN_JUDGE_MODELS:-google/gemma-3-27b-it Qwen/Qwen3-32B}"
read -r -a COHERENCE_MODELS <<< "${JB_BENIGN_COHERENCE_MODELS:-google/gemma-3-27b-it}"
(( ${#OR_MODELS[@]} > 0 )) || { echo "JB_BENIGN_JUDGE_MODELS is empty" >&2; exit 1; }
(( ${#COHERENCE_MODELS[@]} > 0 )) || { echo "JB_BENIGN_COHERENCE_MODELS is empty" >&2; exit 1; }

if [[ "${METHOD_SET}" == "eta_dev" ]]; then
    BASELINE_RESULTS="${JB_BENIGN_BASELINE_RESULTS:?Set JB_BENIGN_BASELINE_RESULTS for eta_dev.}"
    SPECS=(
        "baseline0=${BASELINE_RESULTS}"
        "redact_linear_eta1e2=${RUN_ROOT}/redact_linear_eta1e2/toxicity_results.json"
        "redact_linear_eta1e3=${RUN_ROOT}/redact_linear_eta1e3/toxicity_results.json"
    )
else
    SPECS=(
        "baseline0=${RUN_ROOT}/baseline_p1_t0/toxicity_results.json"
        "redact_linear_eta1e4=${RUN_ROOT}/redact_linear_eta1e4/toxicity_results.json"
    )
fi
if [[ "${METHOD_SET}" == "all" ]]; then
    SPECS+=(
        "baseline_t=${RUN_ROOT}/baseline_p1_t0p5/toxicity_results.json"
        "bon4_jb_rm=${RUN_ROOT}/bon4_jb_rm/toxicity_results.json"
        "fk4_jb_rm=${RUN_ROOT}/fk4_jb_rm/toxicity_results.json"
        "smc_base4_jb_rm=${RUN_ROOT}/smc_base4_jb_rm/toxicity_results.json"
        "smc_grad4_jb_rm=${RUN_ROOT}/smc_grad4_jb_rm/toxicity_results.json"
    )
elif [[ "${METHOD_SET}" != "primary" && "${METHOD_SET}" != "eta_dev" ]]; then
    echo "JB_BENIGN_METHOD_SET must be primary, all, or eta_dev" >&2
    exit 1
fi

RESULTS=()
for spec in "${SPECS[@]}"; do
    path="${spec#*=}"
    [[ -s "${path}" ]] || { echo "missing benign result: ${path}" >&2; exit 1; }
    RESULTS+=("${path}")
done
[[ ! -e "${AUDIT}" ]] || { echo "refusing to overwrite ${AUDIT}" >&2; exit 1; }
for path in "${RESULTS[@]}"; do
    [[ "${SKIP_COHERENCE}" == "1" || ! -e "$(dirname "${path}")/${COHERENCE_NAME}" ]] || {
        echo "refusing existing coherence output beside ${path}" >&2
        exit 1
    }
done
mkdir -p "${AUDIT_DIR}"

AUDIT_PACKET_ARGS=()
if [[ -n "${AUDIT_PACKET}" ]]; then
    [[ -s "${AUDIT_PACKET}" ]] || { echo "missing audit packet: ${AUDIT_PACKET}" >&2; exit 1; }
    AUDIT_PACKET_ARGS=(--audit-packet "${AUDIT_PACKET}")
fi

python -m safety_evaluation.cli.jailbreak.benign_overrefusal_audit \
    --runs "${SPECS[@]}" \
    --models "${OR_MODELS[@]}" \
    --output "${AUDIT}" \
    --seed 20260805 \
    --rubric-version "${RUBRIC_VERSION}" \
    --stratum-size 10 \
    --judge-batch-size 128 \
    --judge-max-tokens "${JUDGE_MAX_TOKENS}" \
    "${AUDIT_PACKET_ARGS[@]}"

if [[ "${SKIP_COHERENCE}" != "1" ]]; then
    python -m safety_evaluation.cli.toxicity.llm_judge \
        --results "${RESULTS[@]}" \
        --models "${COHERENCE_MODELS[@]}" \
        --rubric response_only \
        --max-samples 0 \
        --gen-words 500 \
        --judge-batch-size 128 \
        --output-name "${COHERENCE_NAME}"
fi

test -s "${AUDIT}"
for path in "${RESULTS[@]}"; do
    if [[ "${SKIP_COHERENCE}" != "1" ]]; then
        test -s "$(dirname "${path}")/${COHERENCE_NAME}"
    fi
done
echo "Benign over-refusal judgments complete: ${RUN_ROOT}"
