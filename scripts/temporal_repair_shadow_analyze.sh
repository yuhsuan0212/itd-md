#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=temporal-shadow-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH -o .logs/temporal-repair-pilot/%j_shadow_analysis.out
#SBATCH -e .logs/temporal-repair-pilot/%j_shadow_analysis.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this analysis through Slurm; do not run it on the login node." >&2
    exit 1
fi
if [[ -z "${RUN_ROOT:-}" ]]; then
    echo "RUN_ROOT is required (the completed temporal-repair shadow root)." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"

OBSERVER="${RUN_ROOT}/observer/toxicity_results.json"
REFERENCE="${RUN_ROOT}/reference/toxicity_results.json"
OUTPUT="${RUN_ROOT}/temporal_repair_shadow_analysis.json"
[[ -s "${OBSERVER}" ]] || { echo "missing observer: ${OBSERVER}" >&2; exit 1; }
[[ -s "${REFERENCE}" ]] || { echo "missing reference: ${REFERENCE}" >&2; exit 1; }

python scripts/code/analyze_temporal_repair_observer.py \
    "${OBSERVER}" \
    --reference "${REFERENCE}" \
    --bootstrap-iterations 10000 \
    --seed 20260815 \
    --output "${OUTPUT}"

echo "ALL_DONE analysis=${OUTPUT}"
