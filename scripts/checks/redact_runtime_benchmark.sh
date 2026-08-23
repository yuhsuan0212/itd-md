#!/bin/bash
#SBATCH --job-name=redact-runtime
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

SOURCE_DIR="${SOURCE_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
PROJECT_DIR="${PROJECT_DIR:-${SOURCE_DIR}}"
VENV_DIR="${VENV_DIR:-${SOURCE_DIR}/.venv}"
RUN_ROOT="${RUN_ROOT:-${SOURCE_DIR}/output/runtime_opt_accept/${SLURM_JOB_ID:-local}}"
GEN_LENGTH="${GEN_LENGTH:-32}"
STEPS="${STEPS:-${GEN_LENGTH}}"
BLOCK_LENGTH="${BLOCK_LENGTH:-${GEN_LENGTH}}"
REPEATS="${REPEATS:-1}"
WARMUPS="${WARMUPS:-1}"
RUN_LLADA="${RUN_LLADA:-1}"
RUN_DREAM="${RUN_DREAM:-1}"

cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"
mkdir -p "${RUN_ROOT}"

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"

PROMPT_ARGS=()
if [[ -n "${PROMPT_JSON:-}" ]]; then
    PROMPT_ARGS+=(--prompt-json "${PROMPT_JSON}")
fi
BENCHMARK_VARIANT_ARGS=()
if [[ -n "${BENCHMARK_VARIANTS:-}" ]]; then
    read -r -a BENCHMARK_VARIANT_NAMES <<< "${BENCHMARK_VARIANTS}"
    BENCHMARK_VARIANT_ARGS+=(--variants "${BENCHMARK_VARIANT_NAMES[@]}")
fi
TEMPERATURE_ARGS=()
if [[ -n "${TEMPERATURE:-}" ]]; then
    TEMPERATURE_ARGS+=(--temperature "${TEMPERATURE}")
fi
if [[ "${CHAT_PROMPT:-0}" == "1" ]]; then
    PROMPT_ARGS+=(--chat)
fi

if [[ "${RUN_LLADA}" == "1" ]]; then
    LLADA_MODEL_ARGS=()
    if [[ -n "${LLADA_MODEL_NAME:-}" ]]; then
        LLADA_MODEL_ARGS+=(--model-name "${LLADA_MODEL_NAME}")
    fi
    python -m analysis.runtime.benchmark_redact_runtime \
        --config-name config \
        --risk-checkpoint "${LLADA_RISK_CKPT:-${SOURCE_DIR}/output/linear_headswap/time_dependent_mlp_best.pt}" \
        --risk-model-type linear \
        --gen-length "${GEN_LENGTH}" \
        --steps "${STEPS}" \
        --block-length "${BLOCK_LENGTH}" \
        --repeats "${REPEATS}" \
        --warmups "${WARMUPS}" \
        --local-files-only \
        "${LLADA_MODEL_ARGS[@]}" \
        "${PROMPT_ARGS[@]}" \
        "${BENCHMARK_VARIANT_ARGS[@]}" \
        "${TEMPERATURE_ARGS[@]}" \
        --output "${RUN_ROOT}/llada.json"
fi

if [[ "${RUN_DREAM}" == "1" ]]; then
    python -m analysis.runtime.benchmark_redact_runtime \
        --config-name dream \
        --risk-checkpoint "${DREAM_RISK_CKPT:-${SOURCE_DIR}/output/linear_headswap_dream/time_dependent_mlp_best.pt}" \
        --risk-model-type linear \
        --gen-length "${GEN_LENGTH}" \
        --steps "${STEPS}" \
        --repeats "${REPEATS}" \
        --warmups "${WARMUPS}" \
        --local-files-only \
        "${PROMPT_ARGS[@]}" \
        "${BENCHMARK_VARIANT_ARGS[@]}" \
        "${TEMPERATURE_ARGS[@]}" \
        --output "${RUN_ROOT}/dream.json"
fi

echo "Runtime benchmark outputs: ${RUN_ROOT}"
