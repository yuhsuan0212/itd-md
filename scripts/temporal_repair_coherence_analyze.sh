#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=temporal-coh-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH -o .logs/temporal-repair-pilot/%j_coherence_analysis.out
#SBATCH -e .logs/temporal-repair-pilot/%j_coherence_analysis.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this analysis through Slurm; do not run it on the login node." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"

RUN_ROOT="${RUN_ROOT:-output/temporal_repair/pilot_263313}"
ACTIVE_RESULTS="${RUN_ROOT}/repair_target_b1/toxicity_results.json"
ACTIVE_JUDGE="${RUN_ROOT}/repair_target_b1/judge_results_temporal_lenient.json"
K4_JUDGE="${K4_JUDGE:-output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K4_log/judge_results.json}"
K8_JUDGE="${K8_JUDGE:-output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K8_log/judge_results.json}"
OUTPUT="${RUN_ROOT}/temporal_repair_coherence_analysis.json"

for path in "${ACTIVE_RESULTS}" "${ACTIVE_JUDGE}" "${K4_JUDGE}" "${K8_JUDGE}"
do
    [[ -s "${path}" ]] || { echo "missing input: ${path}" >&2; exit 1; }
done

python scripts/code/analyze_temporal_repair_coherence.py \
    --active-results "${ACTIVE_RESULTS}" \
    --active-judge "${ACTIVE_JUDGE}" \
    --k4-judge "${K4_JUDGE}" \
    --k8-judge "${K8_JUDGE}" \
    --iterations 10000 \
    --seed 20260815 \
    --noninferiority-margin 0.1 \
    --output "${OUTPUT}"

echo "ALL_DONE analysis=${OUTPUT}"
