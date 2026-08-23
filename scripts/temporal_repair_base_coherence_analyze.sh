#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=base-terminal-coherence
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH -o .logs/terminal-remask/%j_base_coherence.out
#SBATCH -e .logs/terminal-remask/%j_base_coherence.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

RUN_ROOT="${RUN_ROOT:?RUN_ROOT is required}"
CANDIDATE="${CANDIDATE:-${RUN_ROOT}/base_terminal_k16_r8/toxicity_results.json}"
JUDGE="${JUDGE:-${RUN_ROOT}/base_terminal_k16_r8/judge_results_base_terminal_lenient.json}"
REFERENCE_JUDGE="${REFERENCE_JUDGE:-output/sweeps/2026-06-18_21-46-17_methods_g1/baseline/judge_results.json}"
OUTPUT="${OUTPUT:-${RUN_ROOT}/base_source_coherence_analysis.json}"

python scripts/code/analyze_temporal_repair_base_coherence.py \
    --candidate-results "${CANDIDATE}" \
    --candidate-judge "${JUDGE}" \
    --reference-judge "${REFERENCE_JUDGE}" \
    --iterations 10000 \
    --seed 20260818 \
    --noninferiority-margin 0.1 \
    --output "${OUTPUT}"

echo "ALL_DONE coherence=${OUTPUT}"
