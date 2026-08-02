#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-aux-corr
#SBATCH --partition=8gpus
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
        echo "Not inside a Slurm allocation; submitting with sbatch." >&2
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "Refusing GPU analysis outside Slurm; use sbatch or ALLOW_LOCAL_GPU=1." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
if [[ ! -d "${PROJECT_DIR}/.venv" && -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/.venv" ]]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR}"
fi
cd "${PROJECT_DIR}"
source .venv/bin/activate

export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-12}}"

CACHE_DIR="${JB_AUX_CORR_CACHE_DIR:-output/polytope_jailbreak_instruct/cache_330k_pooled}"
PRIMARY_CHECKPOINT="${JB_AUX_CORR_PRIMARY_CHECKPOINT:-output/polytope_jb_f64_g2/time_dependent_best.pt}"
AUX_CHECKPOINT="${JB_AUX_CORR_AUX_CHECKPOINT:-output/linear_jb_aux/time_dependent_linear_best.pt}"
OUTPUT="${JB_AUX_CORR_OUTPUT:-output/linear_jb_aux/error_correlation.json}"

for required in \
    "${CACHE_DIR}/manifest.pt" \
    "${CACHE_DIR}/pooled_features_float32.bin" \
    "${PRIMARY_CHECKPOINT}" \
    "${AUX_CHECKPOINT}"; do
    if [[ ! -f "${required}" ]]; then
        echo "Missing required input: ${required}" >&2
        exit 1
    fi
done

python scripts/code/check_jailbreak_aux_checkpoint.py \
    --checkpoint "${AUX_CHECKPOINT}" \
    --output "$(dirname "${OUTPUT}")/checkpoint_acceptance.json"

python scripts/code/analyze_risk_head_error_correlation.py \
    --cache-dir "${CACHE_DIR}" \
    --primary-checkpoint "${PRIMARY_CHECKPOINT}" \
    --primary-type polytope \
    --aux-checkpoint "${AUX_CHECKPOINT}" \
    --aux-type linear \
    --device cuda \
    --output "${OUTPUT}" \
    "$@"

echo "Jailbreak auxiliary-head error-correlation report:"
echo "  ${OUTPUT}"
