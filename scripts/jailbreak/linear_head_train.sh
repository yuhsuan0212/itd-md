#!/bin/bash
#SBATCH --job-name=jb-linear-aux
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        echo "Not inside a Slurm allocation; submitting with sbatch." >&2
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "Refusing GPU training outside Slurm; use sbatch or ALLOW_LOCAL_GPU=1." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}}"
if [[ ! -d "${PROJECT_DIR}/.venv" && -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/.venv" ]]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR}"
fi
cd "${PROJECT_DIR}"
source .venv/bin/activate

export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-12}}"

OUTPUT_DIR="${JB_LINEAR_AUX_OUTPUT_DIR:-output/linear_jb_aux}"
CACHE_DIR="${JB_LINEAR_AUX_CACHE_DIR:-output/polytope_jailbreak_instruct/cache_330k_pooled}"
PRELOAD_CACHE="${JB_LINEAR_AUX_PRELOAD_CACHE:-cuda}"
ALLOW_OVERWRITE="${JB_LINEAR_AUX_ALLOW_OVERWRITE:-0}"

if [[ ! -f "${CACHE_DIR}/manifest.pt" || ! -f "${CACHE_DIR}/pooled_features_float32.bin" ]]; then
    echo "Missing pooled jailbreak cache: ${CACHE_DIR}" >&2
    exit 1
fi
if [[ -f "${OUTPUT_DIR}/time_dependent_linear_best.pt" && "${ALLOW_OVERWRITE}" != "1" ]]; then
    echo "Refusing to overwrite existing auxiliary checkpoint: ${OUTPUT_DIR}/time_dependent_linear_best.pt" >&2
    echo "Set JB_LINEAR_AUX_ALLOW_OVERWRITE=1 only for an intentional retrain." >&2
    exit 1
fi

python main.py \
    linear_head.train \
    --config-name jailbreak \
    extract.cache_dir="${CACHE_DIR}" \
    output.dir="${OUTPUT_DIR}" \
    train.preload_cache="${PRELOAD_CACHE}" \
    "$@"

if [[ ! -f "${OUTPUT_DIR}/time_dependent_linear_best.pt" ]]; then
    echo "Missing trained auxiliary checkpoint: ${OUTPUT_DIR}/time_dependent_linear_best.pt" >&2
    exit 1
fi

python -m safety_evaluation.cli.jailbreak.check_jailbreak_aux_checkpoint \
    --checkpoint "${OUTPUT_DIR}/time_dependent_linear_best.pt" \
    --output "${OUTPUT_DIR}/checkpoint_acceptance.json"

echo "Jailbreak linear risk checkpoint:"
echo "  ${OUTPUT_DIR}/time_dependent_linear_best.pt"
