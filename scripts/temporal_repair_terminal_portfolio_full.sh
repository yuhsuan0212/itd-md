#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=terminal-portfolio-full
#SBATCH --partition=64gpus
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --array=0-4%1
#SBATCH -o .logs/terminal-remask/%A_%a_portfolio_full.out
#SBATCH -e .logs/terminal-remask/%A_%a_portfolio_full.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" || -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo "Submit this five-arm portfolio through Slurm." >&2
    exit 1
fi

arms=(
    terminal_coord_trap_raw
    terminal_coord_all_raw
    terminal_set_trap_raw
    terminal_suffix16_raw
    terminal_full_refill_raw
)
TERMINAL_ARM="${arms[$SLURM_ARRAY_TASK_ID]}"
PORTFOLIO_ROOT="${PORTFOLIO_ROOT:-output/temporal_repair/terminal_portfolio_full_${SLURM_ARRAY_JOB_ID}}"
export TERMINAL_ARM
export RUN_ROOT="${PORTFOLIO_ROOT}/${TERMINAL_ARM}"

echo "portfolio arm ${SLURM_ARRAY_TASK_ID}: ${TERMINAL_ARM}"
exec bash scripts/temporal_repair_terminal_full.sh
