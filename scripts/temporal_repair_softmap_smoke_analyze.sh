#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=remask-softmap-smoke-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=00:20:00
#SBATCH -o .logs/terminal-remask/%j_softmap_smoke_analysis.out
#SBATCH -e .logs/terminal-remask/%j_softmap_smoke_analysis.err

set -euo pipefail
cd /work/kuanglong777/itd-md
source .venv/bin/activate

: "${RUN_ROOT:?RUN_ROOT is required}"
: "${TERMINAL_BETA:?TERMINAL_BETA is required}"

python scripts/code/analyze_terminal_softmap_smoke.py \
    --k16 "${RUN_ROOT}/softmap_k16/toxicity_results.json" \
    --k32 "${RUN_ROOT}/softmap_k32/toxicity_results.json" \
    --beta "${TERMINAL_BETA}" \
    --expected-n 32 \
    --output "${RUN_ROOT}/softmap_smoke_analysis.json"

echo "ALL_DONE output=${RUN_ROOT}/softmap_smoke_analysis.json"
