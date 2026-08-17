#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=temporal-repair-candidate-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH -o .logs/temporal-repair-candidate/%j_analysis.out
#SBATCH -e .logs/temporal-repair-candidate/%j_analysis.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this CPU-only analysis through Slurm." >&2
    exit 1
fi
if [[ -z "${CONTROL_JOB_ID:-}" ]]; then
    echo "CONTROL_JOB_ID is required." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"

RUN_ROOT="${RUN_ROOT:-output/temporal_repair/candidate_control_${CONTROL_JOB_ID}}"
REFERENCE="${REFERENCE:-output/temporal_repair/pilot_263313/k4_reference/toxicity_results.json}"
OUTPUT="${OUTPUT:-${RUN_ROOT}/candidate_control_analysis.json}"

for arm in calibrated_risk_ranked calibrated_random_eligible; do
    result="${RUN_ROOT}/${arm}/toxicity_results.json"
    [[ -s "${result}" ]] || { echo "missing result: ${result}" >&2; exit 1; }
done
SHADOW_RESULT="${RUN_ROOT}/calibrated_preview_veto_shadow/toxicity_results.json"
[[ -s "${SHADOW_RESULT}" ]] || {
    echo "missing shadow result: ${SHADOW_RESULT}" >&2
    exit 1
}
[[ -s "${REFERENCE}" ]] || { echo "missing K4 reference: ${REFERENCE}" >&2; exit 1; }

# This program is CPU-only; the dev partition requires reserving one GPU, but
# the Python process never imports or initializes CUDA.
python scripts/code/analyze_temporal_repair_candidate_control.py \
    "${RUN_ROOT}" \
    --reference "${REFERENCE}" \
    --iterations 10000 \
    --seed 20260816 \
    --output "${OUTPUT}"

python scripts/code/analyze_temporal_repair_observer.py \
    "${SHADOW_RESULT}" \
    --reference "${REFERENCE}" \
    --bootstrap-iterations 10000 \
    --seed 20260816 \
    --output "${RUN_ROOT}/calibrated_shadow_observer_analysis.json"

python scripts/code/analyze_temporal_repair_shadow_extensions.py \
    "${SHADOW_RESULT}" \
    --reference "${REFERENCE}" \
    --iterations 10000 \
    --seed 20260816 \
    --output "${RUN_ROOT}/shadow_extension_analysis.json"

echo "ALL_DONE analysis=${OUTPUT}"
