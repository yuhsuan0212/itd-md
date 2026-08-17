#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=terminal-full-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH -o .logs/terminal-remask/%j_full_analysis.out
#SBATCH -e .logs/terminal-remask/%j_full_analysis.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this analysis through Slurm." >&2
    exit 1
fi
: "${FULL_JOB_ID:?FULL_JOB_ID is required}"
: "${TERMINAL_ARM:?TERMINAL_ARM is required}"

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"

RUN_ROOT="${RUN_ROOT:-output/temporal_repair/terminal_full_${TERMINAL_ARM}_${FULL_JOB_ID}}"
CANDIDATE="${RUN_ROOT}/toxicity_results.json"
REFERENCE="${REFERENCE:-output/runtime_opt_full/toxicity_linear_k4_safe/toxicity_results.json}"
DEV_INDICES="${DEV_INDICES:-output/temporal_repair/fixed_dev/subset_n512_seed20260704_sample_indices.json}"
DEV_CANDIDATE="${DEV_CANDIDATE:-output/temporal_repair/terminal_asym_veto_dev_2026-08-16_21-44/asym_polytope/toxicity_results.json}"
OUTPUT="${RUN_ROOT}/terminal_full_analysis.json"

for path in "${CANDIDATE}" "${REFERENCE}" "${DEV_INDICES}" "${DEV_CANDIDATE}"; do
    [[ -s "${path}" ]] || { echo "missing input: ${path}" >&2; exit 1; }
done

python scripts/code/analyze_temporal_repair_terminal_full.py \
    --candidate "${CANDIDATE}" \
    --reference "${REFERENCE}" \
    --dev-indices "${DEV_INDICES}" \
    --dev-candidate "${DEV_CANDIDATE}" \
    --iterations 10000 \
    --seed 20260816 \
    --output "${OUTPUT}"

echo "ALL_DONE analysis=${OUTPUT}"
