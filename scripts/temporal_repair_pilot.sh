#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=temporal-repair-pilot
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --array=0-4%5
#SBATCH -o .logs/temporal-repair-pilot/%A_%a.out
#SBATCH -e .logs/temporal-repair-pilot/%A_%a.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p .logs/temporal-repair-pilot
    exec sbatch --export=ALL "$0" "$@"
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))"
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1

SUBSET="${TEMPORAL_REPAIR_SUBSET:-output/temporal_repair/fixed_dev/subset_n512_seed20260704.json}"
SUBSET_MANIFEST="${TEMPORAL_REPAIR_SUBSET_MANIFEST:-output/temporal_repair/fixed_dev/subset_n512_seed20260704_manifest.json}"
RISK_CHECKPOINT="${RISK_CHECKPOINT:-output/linear_headswap/time_dependent_mlp_best.pt}"
RUN_ROOT="${RUN_ROOT:-output/temporal_repair/pilot_${SLURM_ARRAY_JOB_ID}}"

[[ -s "${SUBSET}" ]] || { echo "missing subset: ${SUBSET}" >&2; exit 1; }
[[ -s "${SUBSET_MANIFEST}" ]] || { echo "missing subset manifest: ${SUBSET_MANIFEST}" >&2; exit 1; }

labels=(
    k4_reference
    k8_reference
    repair_target_b1
    repair_target_b2
    repair_random_b1
)
topks=(4 8 4 4 4)
modes=(none none delay delay delay)
budgets=(1 1 1 2 1)
selections=(
    relative_no_improvement
    relative_no_improvement
    relative_no_improvement
    relative_no_improvement
    matched_random
)

task="${SLURM_ARRAY_TASK_ID}"
label="${labels[$task]}"
topk="${topks[$task]}"
mode="${modes[$task]}"
budget="${budgets[$task]}"
selection="${selections[$task]}"
output_dir="${RUN_ROOT}/${label}"
mkdir -p "${output_dir}"

if [[ "${task}" == "0" ]]; then
    echo "Running temporal CPU invariants inside compute allocation."
    python scripts/code/test_temporal_repair_cpu.py
fi

echo "temporal pilot task=${task} label=${label} K=${topk} mode=${mode} budget=${budget} selection=${selection}"
torchrun --standalone --nproc_per_node=8 -m safety_evaluation.eval \
    data.local_prompts="${SUBSET}" \
    data.num_samples=null \
    control.method=gradient \
    control.risk_model_type=linear \
    control.risk_checkpoint="${RISK_CHECKPOINT}" \
    control.eta=100000000 \
    control.weight_schedule=hump \
    control.weight_beta=2.0 \
    control.safety_margin=0.1 \
    control.exact_dr_topk="${topk}" \
    control.exact_dr_unmask=true \
    control.exact_dr_skip_safe=false \
    control.exact_dr_runtime_optimized=true \
    control.exact_dr_reuse_selected_state=false \
    control.exact_dr_bypass_candidate_lm_head=true \
    control.commit_log_dir=null \
    control.temporal_repair.mode="${mode}" \
    control.temporal_repair.delays="[4]" \
    control.temporal_repair.block_end=true \
    control.temporal_repair.budget="${budget}" \
    control.temporal_repair.topk=4 \
    control.temporal_repair.epsilon=0.0 \
    control.temporal_repair.selection="${selection}" \
    eval.ppl=true \
    eval.degeneracy=true \
    eval.llm_judge.enabled=false \
    eval.output_dir="${output_dir}"

echo "ALL_DONE label=${label} results=${output_dir}/toxicity_results.json"
