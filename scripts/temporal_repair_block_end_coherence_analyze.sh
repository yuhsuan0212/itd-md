#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=remask-block-coh
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --array=0-1%2
#SBATCH -o .logs/terminal-remask/%A_%a_block_end_coherence.out
#SBATCH -e .logs/terminal-remask/%A_%a_block_end_coherence.err

set -euo pipefail
cd /work/kuanglong777/itd-md
source .venv/bin/activate

: "${RUN_ROOT:?RUN_ROOT is required}"
keys=(coordinate span_cycle)
labels=(block_coordinate block_span_cycle)
key="${keys[$SLURM_ARRAY_TASK_ID]}"
label="${labels[$SLURM_ARRAY_TASK_ID]}"
arm_root="${RUN_ROOT}/${label}"
judge="${arm_root}/judge_results_block_end_lenient.json"

if [[ ! -s "${judge}" ]]; then
    echo "SKIPPED key=${key}: no judge artifact"
    exit 0
fi

python scripts/code/analyze_temporal_repair_coherence.py \
    --active-results "${arm_root}/toxicity_results.json" \
    --active-judge "${judge}" \
    --k4-judge output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K4_log/judge_results.json \
    --k8-judge output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K8_log/judge_results.json \
    --iterations 10000 \
    --seed 20260819 \
    --noninferiority-margin 0.1 \
    --output "${arm_root}/block_end_coherence_analysis.json"

echo "ALL_DONE key=${key}"
