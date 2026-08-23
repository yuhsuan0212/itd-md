#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=base-terminal-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH -o .logs/terminal-remask/%j_base_source_analysis.out
#SBATCH -e .logs/terminal-remask/%j_base_source_analysis.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

RUN_ROOT="${RUN_ROOT:?RUN_ROOT is required}"
STAGE="${STAGE:?STAGE is required}"
REFERENCE="${REFERENCE:-output/sweeps/2026-06-18_21-46-17_methods_g1/baseline/toxicity_results.json}"
CANDIDATE="${CANDIDATE:-${RUN_ROOT}/base_terminal_k16_r8/toxicity_results.json}"
OUTPUT="${OUTPUT:-${RUN_ROOT}/base_source_analysis.json}"

args=(
    --reference "${REFERENCE}"
    --candidate "${CANDIDATE}"
    --stage "${STAGE}"
    --iterations 10000
    --seed 20260818
    --output "${OUTPUT}"
)
if [[ -n "${IDENTITY:-}" ]]; then
    args+=(--identity "${IDENTITY}")
fi

# CPU-only; the dev queue requires a GPU reservation.
python scripts/code/analyze_temporal_repair_base_source.py "${args[@]}"
echo "ALL_DONE analysis=${OUTPUT}"
