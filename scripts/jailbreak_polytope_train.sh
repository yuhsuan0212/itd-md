#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-poly-full
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        echo "Not inside a Slurm allocation; submitting to a compute node with sbatch." >&2
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "Refusing to run GPU training outside Slurm. Use sbatch, or set ALLOW_LOCAL_GPU=1 explicitly." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
if [[ ! -d "${PROJECT_DIR}/.venv" && -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/.venv" ]]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR}"
fi
cd "${PROJECT_DIR}"
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

detect_gpu_count() {
    local raw="${SLURM_GPUS_ON_NODE:-${SLURM_GPUS_PER_NODE:-}}"
    if [[ -z "${raw}" ]]; then
        echo ""
        return
    fi
    if [[ "${raw}" =~ ^[0-9]+$ ]]; then
        echo "${raw}"
        return
    fi
    if [[ "${raw}" =~ :([0-9]+) ]]; then
        echo "${BASH_REMATCH[1]}"
        return
    fi
    if [[ "${raw}" =~ ^([0-9]+)\(x[0-9]+\)$ ]]; then
        echo "${BASH_REMATCH[1]}"
        return
    fi
    echo ""
}

GPU_COUNT_DETECTED="$(detect_gpu_count)"
NPROC_PER_NODE="${NPROC_PER_NODE:-${GPU_COUNT_DETECTED:-1}}"
if [[ -z "${OMP_NUM_THREADS:-}" ]]; then
    if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
        export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / NPROC_PER_NODE ))
    else
        export OMP_NUM_THREADS=12
    fi
fi
if [[ "${OMP_NUM_THREADS}" -lt 1 ]]; then
    export OMP_NUM_THREADS=1
fi

OUTPUT_DIR="${JB_POLY_OUTPUT_DIR:-output/polytope_jb_f64_g2}"
CACHE_DIR="${JB_POLY_CACHE_DIR:-output/polytope_jailbreak_instruct/cache_330k_pooled}"
PRELOAD_CACHE="${JB_POLY_PRELOAD_CACHE:-cuda}"
RUN_TIME_INDEPENDENT="${JB_POLY_RUN_TIME_INDEPENDENT:-false}"
PIPELINE_COMMAND="${JB_POLY_COMMAND:-}"
if [[ -z "${PIPELINE_COMMAND}" ]]; then
    PIPELINE_COMMAND="polytope"
    if [[ "${JB_POLY_REUSE_CACHE:-1}" == "1" \
        && -f "${CACHE_DIR}/manifest.pt" \
        && -f "${CACHE_DIR}/pooled_features_float32.bin" ]]; then
        PIPELINE_COMMAND="polytope.train"
    fi
fi

python main.py \
    --launcher torchrun \
    --nproc-per-node "${NPROC_PER_NODE}" \
    "${PIPELINE_COMMAND}" \
    --config-name jailbreak_polytope \
    output.dir="${OUTPUT_DIR}" \
    extract.cache_dir="${CACHE_DIR}" \
    train.preload_cache="${PRELOAD_CACHE}" \
    train.run_time_independent="${RUN_TIME_INDEPENDENT}" \
    "$@"

if [[ ! -f "${OUTPUT_DIR}/time_dependent_best.pt" && ! -f "${OUTPUT_DIR}/time_dependent_last.pt" ]]; then
    echo "No time_dependent checkpoint found in ${OUTPUT_DIR}" >&2
    exit 1
fi

echo "Jailbreak polytope outputs:"
echo "  ${OUTPUT_DIR}/time_dependent_best.pt (if validation metric was available)"
echo "  ${OUTPUT_DIR}/time_dependent_last.pt"
