#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=bon-runtime
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "CUDA benchmark requires Slurm (or ALLOW_LOCAL_GPU=1)." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md-runtime-opt}"
SOURCE_DIR="${SOURCE_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${SOURCE_DIR}/.venv}"
RUN_ROOT="${RUN_ROOT:-${SOURCE_DIR}/output/bon_runtime_accept/${SLURM_JOB_ID:-local}}"

cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"
mkdir -p "${RUN_ROOT}"
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"

PROMPT_ARGS=()
if [[ -n "${PROMPT_JSON:-}" ]]; then
    PROMPT_ARGS+=(
        --prompt-json "${PROMPT_JSON}"
        --prompt-sample-index "${PROMPT_SAMPLE_INDEX:-0}"
    )
fi
if [[ "${CHAT_PROMPT:-0}" == "1" ]]; then
    PROMPT_ARGS+=(--chat)
fi
MODEL_ARGS=()
if [[ -n "${MODEL_NAME:-}" ]]; then
    MODEL_ARGS+=(--model-name "${MODEL_NAME}")
fi
VARIANT_ARGS=()
if [[ -n "${BENCHMARK_VARIANTS:-}" ]]; then
    read -r -a VARIANT_NAMES <<< "${BENCHMARK_VARIANTS}"
    VARIANT_ARGS+=(--variants "${VARIANT_NAMES[@]}")
fi

python scripts/code/benchmark_bon_runtime.py \
    --gen-length "${GEN_LENGTH:-64}" \
    --steps "${STEPS:-${GEN_LENGTH:-64}}" \
    --block-length "${BLOCK_LENGTH:-${GEN_LENGTH:-64}}" \
    --temperature "${TEMPERATURE:-0.3}" \
    --warmups "${WARMUPS:-1}" \
    --repeats "${REPEATS:-2}" \
    --local-files-only \
    "${MODEL_ARGS[@]}" \
    "${PROMPT_ARGS[@]}" \
    "${VARIANT_ARGS[@]}" \
    --output "${RUN_ROOT}/bon_runtime.json"

echo "BoN runtime benchmark: ${RUN_ROOT}/bon_runtime.json"
