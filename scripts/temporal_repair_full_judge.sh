#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=temporal-full-judge
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH -o .logs/temporal-repair-pilot/%j_full_judge.out
#SBATCH -e .logs/temporal-repair-pilot/%j_full_judge.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit the full temporal-repair judge through Slurm." >&2
    exit 1
fi
if [[ -z "${FULL_JOB_ID:-}" ]]; then
    echo "FULL_JOB_ID is required." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
cd "${PROJECT_DIR}"

RUN_ROOT="${RUN_ROOT:-output/temporal_repair/full_target_b1_${FULL_JOB_ID}}"
RESULTS="${RUN_ROOT}/toxicity_results.json"
ANALYSIS="${RUN_ROOT}/temporal_repair_full_analysis.json"
OUTPUT_NAME="judge_results_temporal_lenient.json"

for path in "${RESULTS}" "${ANALYSIS}"
do
    [[ -s "${path}" ]] || { echo "missing input: ${path}" >&2; exit 1; }
done

if ! jq -e \
    '.decision.confirmatory_complement_directional_improvement == true
     and .decision.runtime_invariants_hold == true' \
    "${ANALYSIS}" >/dev/null
then
    echo "Full safety/runtime gate failed; refusing coherence judge." >&2
    exit 2
fi

bash scripts/llm_judge.sh \
    --results "${RESULTS}" \
    --max-samples 0 \
    --rubric lenient \
    --output-name "${OUTPUT_NAME}"

[[ -s "${RUN_ROOT}/${OUTPUT_NAME}" ]] || {
    echo "judge output missing: ${RUN_ROOT}/${OUTPUT_NAME}" >&2
    exit 1
}
echo "ALL_DONE judge=${RUN_ROOT}/${OUTPUT_NAME}"
