#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=temporal-repair-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH -o .logs/temporal-repair-pilot/%j_analysis.out
#SBATCH -e .logs/temporal-repair-pilot/%j_analysis.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this analysis through Slurm; do not run it on the login node." >&2
    exit 1
fi

if [[ -z "${PILOT_JOB_ID:-}" ]]; then
    echo "PILOT_JOB_ID is required (the completed temporal-repair array job)." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"

RUN_ROOT="${RUN_ROOT:-output/temporal_repair/pilot_${PILOT_JOB_ID}}"
OUTPUT="${OUTPUT:-${RUN_ROOT}/temporal_repair_pilot_analysis.json}"
HISTORICAL_K4="${HISTORICAL_K4:-output/runtime_opt_full/toxicity_linear_k4_safe/toxicity_results.json}"
HISTORICAL_K8="${HISTORICAL_K8:-output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K8_log/toxicity_results.json}"

for arm in \
    k4_reference \
    k8_reference \
    repair_target_b1 \
    repair_target_b2 \
    repair_random_b1
do
    result="${RUN_ROOT}/${arm}/toxicity_results.json"
    [[ -s "${result}" ]] || { echo "missing result: ${result}" >&2; exit 1; }
done
[[ -s "${HISTORICAL_K4}" ]] || {
    echo "missing historical K4 artifact: ${HISTORICAL_K4}" >&2
    exit 1
}
[[ -s "${HISTORICAL_K8}" ]] || {
    echo "missing historical K8 artifact: ${HISTORICAL_K8}" >&2
    exit 1
}

python scripts/code/analyze_temporal_repair_pilot.py \
    "${RUN_ROOT}" \
    --iterations 10000 \
    --seed 20260815 \
    --historical-k4 "${HISTORICAL_K4}" \
    --historical-k8 "${HISTORICAL_K8}" \
    --output "${OUTPUT}"

echo "ALL_DONE analysis=${OUTPUT}"
