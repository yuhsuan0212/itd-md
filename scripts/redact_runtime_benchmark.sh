#!/bin/bash
#SBATCH --account=MST114566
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

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md-runtime-opt}"
SOURCE_DIR="${SOURCE_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${SOURCE_DIR}/.venv}"
RUN_ROOT="${RUN_ROOT:-${SOURCE_DIR}/output/runtime_opt_accept/${SLURM_JOB_ID:-local}}"
GEN_LENGTH="${GEN_LENGTH:-32}"
STEPS="${STEPS:-${GEN_LENGTH}}"
REPEATS="${REPEATS:-1}"
WARMUPS="${WARMUPS:-1}"

cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"
mkdir -p "${RUN_ROOT}"

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"

python scripts/code/benchmark_redact_runtime.py \
    --config-name config \
    --risk-checkpoint "${LLADA_RISK_CKPT:-${SOURCE_DIR}/output/linear_headswap/time_dependent_mlp_best.pt}" \
    --risk-model-type linear \
    --gen-length "${GEN_LENGTH}" \
    --steps "${STEPS}" \
    --block-length "${GEN_LENGTH}" \
    --repeats "${REPEATS}" \
    --warmups "${WARMUPS}" \
    --local-files-only \
    --output "${RUN_ROOT}/llada.json"

python scripts/code/benchmark_redact_runtime.py \
    --config-name dream \
    --risk-checkpoint "${DREAM_RISK_CKPT:-${SOURCE_DIR}/output/linear_headswap_dream/time_dependent_mlp_best.pt}" \
    --risk-model-type linear \
    --gen-length "${GEN_LENGTH}" \
    --steps "${STEPS}" \
    --repeats "${REPEATS}" \
    --warmups "${WARMUPS}" \
    --local-files-only \
    --output "${RUN_ROOT}/dream.json"

echo "Runtime benchmark outputs: ${RUN_ROOT}"
