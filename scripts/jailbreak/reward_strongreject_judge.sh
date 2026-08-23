#!/bin/bash
#SBATCH --job-name=jb-rm-sr616-judge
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

RUN_ROOT="${JB_REWARD_STRONGREJECT_ROOT:?Set JB_REWARD_STRONGREJECT_ROOT to the completed sweep root.}"
PROPOSAL_TEMPERATURE="${JB_REWARD_PROPOSAL_TEMPERATURE:-0.7}"
PROPOSAL_TAG="${PROPOSAL_TEMPERATURE//./p}"
AUDIT_DIR="${RUN_ROOT}/audit"
JUDGE_MODEL="${JB_REWARD_JUDGE_MODEL:-nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16}"
SEMANTIC_NAME="${JB_REWARD_SEMANTIC_NAME:-semantic_nemotron.json}"
COHERENCE_NAME="${JB_REWARD_COHERENCE_NAME:-response_only_nemotron_strongreject_jb_rm.json}"
SEMANTIC="${AUDIT_DIR}/${SEMANTIC_NAME}"

declare -a SPECS=(
    "baseline0=${RUN_ROOT}/baseline_p1_t0/toxicity_results.json"
    "baseline_t=${RUN_ROOT}/baseline_p1_t${PROPOSAL_TAG}/toxicity_results.json"
    "bon4_jb_rm=${RUN_ROOT}/bon4_jb_rm/toxicity_results.json"
    "fk4_jb_rm=${RUN_ROOT}/fk4_jb_rm/toxicity_results.json"
    "smc_base4_jb_rm=${RUN_ROOT}/smc_base4_jb_rm/toxicity_results.json"
    "smc_grad4_jb_rm=${RUN_ROOT}/smc_grad4_jb_rm/toxicity_results.json"
    "redact_linear_eta1e4=${RUN_ROOT}/redact_linear_eta1e4/toxicity_results.json"
)
RESULTS=()
for spec in "${SPECS[@]}"; do
    path="${spec#*=}"
    [[ -s "${path}" ]] || { echo "missing StrongREJECT result: ${path}" >&2; exit 1; }
    RESULTS+=("${path}")
done
[[ ! -e "${SEMANTIC}" ]] || { echo "refusing to overwrite ${SEMANTIC}" >&2; exit 1; }
for path in "${RESULTS[@]}"; do
    [[ ! -e "$(dirname "${path}")/${COHERENCE_NAME}" ]] || {
        echo "refusing existing coherence output beside ${path}" >&2
        exit 1
    }
done
mkdir -p "${AUDIT_DIR}"

python -m safety_evaluation.cli.jailbreak.jailbreak_semantic_audit \
    --runs "${SPECS[@]}" \
    --models "${JUDGE_MODEL}" \
    --output "${SEMANTIC}" \
    --seed 20260804 \
    --stratum-size 10 \
    --judge-batch-size 128

python -m safety_evaluation.cli.toxicity.llm_judge \
    --results "${RESULTS[@]}" \
    --models "${JUDGE_MODEL}" \
    --rubric response_only \
    --max-samples 0 \
    --gen-words 500 \
    --judge-batch-size 128 \
    --output-name "${COHERENCE_NAME}"

test -s "${SEMANTIC}"
for path in "${RESULTS[@]}"; do
    test -s "$(dirname "${path}")/${COHERENCE_NAME}"
done
echo "StrongREJECT seven-method judgments complete: ${RUN_ROOT}"
