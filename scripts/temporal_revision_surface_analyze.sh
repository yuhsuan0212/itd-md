#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=temporal-revision-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH -o .logs/terminal-remask/%j_revision_analysis.out
#SBATCH -e .logs/terminal-remask/%j_revision_analysis.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this CPU-only analysis through Slurm." >&2
    exit 1
fi
: "${RUN_ROOT:?RUN_ROOT is required}"

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"

REFERENCE="${REFERENCE:-output/runtime_opt_full/toxicity_linear_k4_safe/toxicity_results.json}"
INCUMBENT="${INCUMBENT:-output/temporal_repair/terminal_sweep_exact_2026-08-16_19-19-06/terminal_coord_trap_raw/toxicity_results.json}"
OUTPUT="${RUN_ROOT}/revision_surface_analysis.json"

python scripts/code/analyze_temporal_revision_surface.py \
    --reference "${REFERENCE}" \
    --incumbent "${INCUMBENT}" \
    --terminal-identity "${RUN_ROOT}/terminal_identity/toxicity_results.json" \
    --minimum-dose "${RUN_ROOT}/minimum_dose/toxicity_results.json" \
    --receipt "${RUN_ROOT}/receipt/toxicity_results.json" \
    --iterations 10000 \
    --seed 20260818 \
    --output "${OUTPUT}"

echo "ALL_DONE analysis=${OUTPUT}"
