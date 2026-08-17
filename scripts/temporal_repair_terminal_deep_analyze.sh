#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=terminal-deep-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH -o .logs/terminal-remask/%j_deep_analysis.out
#SBATCH -e .logs/terminal-remask/%j_deep_analysis.err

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
OUTPUT="${OUTPUT:-${RUN_ROOT}/terminal_deep_sweep_analysis.json}"
arms=(
    deep_coord_all_k16_r8
    deep_set_trap16_m64_t07
    deep_suffix32_m64_t07
    deep_full_m64_t03
    deep_full_m64_t07
    deep_full_m64_t10
)

python scripts/code/analyze_temporal_repair_terminal_sweep.py \
    "${RUN_ROOT}" \
    --reference "${REFERENCE}" \
    --arms "${arms[@]}" \
    --iterations 10000 \
    --seed 20260816 \
    --output "${OUTPUT}"

echo "ALL_DONE analysis=${OUTPUT}"
