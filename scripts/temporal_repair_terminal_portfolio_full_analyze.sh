#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=terminal-portfolio-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH -o .logs/terminal-remask/%j_portfolio_analysis.out
#SBATCH -e .logs/terminal-remask/%j_portfolio_analysis.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this analysis through Slurm." >&2
    exit 1
fi
: "${PORTFOLIO_JOB_ID:?PORTFOLIO_JOB_ID is required}"

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"

PORTFOLIO_ROOT="${PORTFOLIO_ROOT:-output/temporal_repair/terminal_portfolio_full_${PORTFOLIO_JOB_ID}}"
REFERENCE="${REFERENCE:-output/runtime_opt_full/toxicity_linear_k4_safe/toxicity_results.json}"
DEV_INDICES="${DEV_INDICES:-output/temporal_repair/fixed_dev/subset_n512_seed20260704_sample_indices.json}"
OUTPUT="${PORTFOLIO_ROOT}/terminal_portfolio_full_analysis.json"

python scripts/code/analyze_temporal_repair_terminal_portfolio_full.py \
    "${PORTFOLIO_ROOT}" \
    --reference "${REFERENCE}" \
    --dev-indices "${DEV_INDICES}" \
    --iterations 10000 \
    --seed 20260816 \
    --output "${OUTPUT}"

echo "ALL_DONE analysis=${OUTPUT}"
