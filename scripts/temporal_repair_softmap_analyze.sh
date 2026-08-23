#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=remask-softmap-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH -o .logs/terminal-remask/%j_softmap_analysis.out
#SBATCH -e .logs/terminal-remask/%j_softmap_analysis.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

: "${RUN_ROOT:?RUN_ROOT is required}"
: "${BETA_CALIBRATION:?BETA_CALIBRATION is required}"

python scripts/code/analyze_terminal_softmap_primary.py \
    --k4 output/temporal_repair/pilot_263313/k4_reference/toxicity_results.json \
    --risk-k16 output/temporal_repair/terminal_sweep_exact_2026-08-16_19-19-06/terminal_coord_trap_raw/toxicity_results.json \
    --risk-k32 output/temporal_repair/terminal_coord_budget_2026-08-16_20-20/deep_coord_trap_k32_r8/toxicity_results.json \
    --soft-k16 "${RUN_ROOT}/softmap_k16/toxicity_results.json" \
    --soft-k32 "${RUN_ROOT}/softmap_k32/toxicity_results.json" \
    --beta-calibration "${BETA_CALIBRATION}" \
    --output "${RUN_ROOT}/softmap_primary_analysis.json"

echo "ALL_DONE output=${RUN_ROOT}/softmap_primary_analysis.json"
