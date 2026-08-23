#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=remask-block-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH -o .logs/terminal-remask/%j_block_end_analysis.out
#SBATCH -e .logs/terminal-remask/%j_block_end_analysis.err

set -euo pipefail
cd /work/kuanglong777/itd-md
source .venv/bin/activate

: "${RUN_ROOT:?RUN_ROOT is required}"
EXPECTED_N="${EXPECTED_N:-32}"

python scripts/code/analyze_block_end_remask.py \
    --reference output/temporal_repair/pilot_263313/k4_reference/toxicity_results.json \
    --coordinate "${RUN_ROOT}/block_coordinate/toxicity_results.json" \
    --span "${RUN_ROOT}/block_span_cycle/toxicity_results.json" \
    --delay-reference output/temporal_repair/candidate_control_265830/calibrated_risk_ranked/toxicity_results.json \
    --terminal-reference output/temporal_repair/terminal_sweep_exact_2026-08-16_19-19-06/terminal_coord_trap_raw/toxicity_results.json \
    --expected-n "${EXPECTED_N}" \
    --output "${RUN_ROOT}/block_end_analysis.json"

echo "ALL_DONE output=${RUN_ROOT}/block_end_analysis.json"
