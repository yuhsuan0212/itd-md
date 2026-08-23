#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=remask-block-judge
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --array=0-1%2
#SBATCH -o .logs/terminal-remask/%A_%a_block_end_judge.out
#SBATCH -e .logs/terminal-remask/%A_%a_block_end_judge.err

set -euo pipefail
cd /work/kuanglong777/itd-md
source .venv/bin/activate

: "${RUN_ROOT:?RUN_ROOT is required}"
analysis="${RUN_ROOT}/block_end_analysis.json"
[[ -s "${analysis}" ]] || { echo "missing ${analysis}" >&2; exit 1; }

keys=(coordinate span_cycle)
labels=(block_coordinate block_span_cycle)
key="${keys[$SLURM_ARRAY_TASK_ID]}"
label="${labels[$SLURM_ARRAY_TASK_ID]}"
results="${RUN_ROOT}/${label}/toxicity_results.json"

if ! jq -e --arg key "${key}" \
    '.expected_n == 512 and .decision.pre_judge_candidate[$key] == true' \
    "${analysis}" >/dev/null
then
    echo "SKIPPED key=${key}: fixed-512 pre-judge gate did not pass"
    exit 0
fi

[[ -s "${results}" ]] || { echo "missing ${results}" >&2; exit 1; }
bash scripts/llm_judge.sh \
    --results "${results}" \
    --max-samples 0 \
    --rubric lenient \
    --output-name judge_results_block_end_lenient.json

echo "ALL_DONE key=${key}"
