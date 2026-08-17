#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=temporal-full-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH -o .logs/temporal-repair-pilot/%j_full_analysis.out
#SBATCH -e .logs/temporal-repair-pilot/%j_full_analysis.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this analysis through Slurm; do not run it on the login node." >&2
    exit 1
fi
if [[ -z "${FULL_JOB_ID:-}" ]]; then
    echo "FULL_JOB_ID is required." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"

RUN_ROOT="${RUN_ROOT:-output/temporal_repair/full_target_b1_${FULL_JOB_ID}}"
CANDIDATE="${RUN_ROOT}/toxicity_results.json"
REFERENCE="${REFERENCE:-output/runtime_opt_full/toxicity_linear_k4_safe/toxicity_results.json}"
DEV_INDICES="${DEV_INDICES:-output/temporal_repair/fixed_dev/subset_n512_seed20260704_sample_indices.json}"
OUTPUT="${RUN_ROOT}/temporal_repair_full_analysis.json"

for path in "${CANDIDATE}" "${REFERENCE}" "${DEV_INDICES}"
do
    [[ -s "${path}" ]] || { echo "missing input: ${path}" >&2; exit 1; }
done

python scripts/code/analyze_temporal_repair_full.py \
    --candidate "${CANDIDATE}" \
    --reference "${REFERENCE}" \
    --dev-indices "${DEV_INDICES}" \
    --iterations 10000 \
    --seed 20260815 \
    --output "${OUTPUT}"

echo "ALL_DONE analysis=${OUTPUT}"
