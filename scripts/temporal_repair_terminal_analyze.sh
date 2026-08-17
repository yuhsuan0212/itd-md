#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=terminal-remask-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH -o .logs/terminal-remask/%j_analysis.out
#SBATCH -e .logs/terminal-remask/%j_analysis.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this CPU-only analysis through Slurm." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"

RUN_ROOT="${RUN_ROOT:?RUN_ROOT is required}"
REFERENCE="${REFERENCE:-output/temporal_repair/pilot_263313/k4_reference/toxicity_results.json}"
OUTPUT="${OUTPUT:-${RUN_ROOT}/terminal_sweep_analysis.json}"

for arm in \
    terminal_coord_trap_raw \
    terminal_coord_all_raw \
    terminal_set_trap_raw \
    terminal_suffix16_raw \
    terminal_full_refill_raw \
    terminal_coord_all_control; do
    result="${RUN_ROOT}/${arm}/toxicity_results.json"
    [[ -s "${result}" ]] || { echo "missing result: ${result}" >&2; exit 1; }
done
[[ -s "${REFERENCE}" ]] || { echo "missing reference: ${REFERENCE}" >&2; exit 1; }

# CPU-only aggregation. The dev partition requires reserving a GPU, but this
# Python process never imports torch or initializes CUDA.
python scripts/code/analyze_temporal_repair_terminal_sweep.py \
    "${RUN_ROOT}" \
    --reference "${REFERENCE}" \
    --iterations 10000 \
    --seed 20260816 \
    --output "${OUTPUT}"

echo "ALL_DONE analysis=${OUTPUT}"
