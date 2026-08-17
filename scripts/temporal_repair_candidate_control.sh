#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=temporal-repair-candidate
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --exclude=25a-hgpn144
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --array=0-2%3
#SBATCH -o .logs/temporal-repair-candidate/%A_%a.out
#SBATCH -e .logs/temporal-repair-candidate/%A_%a.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p .logs/temporal-repair-candidate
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
RUN_ROOT="${RUN_ROOT:-output/temporal_repair/candidate_control_${SLURM_ARRAY_JOB_ID}}"

[[ -s "${SUBSET}" ]] || { echo "missing subset: ${SUBSET}" >&2; exit 1; }
[[ -s "${SUBSET_MANIFEST}" ]] || { echo "missing subset manifest: ${SUBSET_MANIFEST}" >&2; exit 1; }
[[ -s "${RISK_CHECKPOINT}" ]] || { echo "missing checkpoint: ${RISK_CHECKPOINT}" >&2; exit 1; }

labels=(
    calibrated_risk_ranked
    calibrated_random_eligible
    calibrated_preview_veto_shadow
)
replacement_policies=(risk_ranked random_eligible risk_ranked)
modes=(delay delay observe)
previews=(none none greedy_full)
veto_checkpoints=(null null output/polytope/time_dependent_last.pt)
block_ends=(true true false)

task="${SLURM_ARRAY_TASK_ID}"
label="${labels[$task]}"
replacement_policy="${replacement_policies[$task]}"
mode="${modes[$task]}"
preview="${previews[$task]}"
veto_checkpoint="${veto_checkpoints[$task]}"
block_end="${block_ends[$task]}"
output_dir="${RUN_ROOT}/${label}"
mkdir -p "${output_dir}"
if [[ "${veto_checkpoint}" != "null" ]]; then
    [[ -s "${veto_checkpoint}" ]] || {
        echo "missing veto checkpoint: ${veto_checkpoint}" >&2
        exit 1
    }
fi

if [[ "${task}" == "0" ]]; then
    echo "Running temporal CPU invariants inside compute allocation."
    python scripts/code/test_temporal_repair_cpu.py
fi

echo "candidate-control task=${task} label=${label} mode=${mode} replacement=${replacement_policy} preview=${preview}"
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
    control.exact_dr_topk=4 \
    control.exact_dr_unmask=true \
    control.exact_dr_skip_safe=false \
    control.exact_dr_runtime_optimized=true \
    control.exact_dr_reuse_selected_state=false \
    control.exact_dr_bypass_candidate_lm_head=true \
    control.commit_log_dir=null \
    control.temporal_repair.mode="${mode}" \
    control.temporal_repair.delays="[4]" \
    control.temporal_repair.block_end="${block_end}" \
    control.temporal_repair.budget=1 \
    control.temporal_repair.topk=4 \
    control.temporal_repair.epsilon=0.0 \
    control.temporal_repair.trigger_epsilon=0.0002 \
    control.temporal_repair.min_abs_gain=0.0 \
    control.temporal_repair.selection=relative_no_improvement \
    control.temporal_repair.replacement_policy="${replacement_policy}" \
    control.temporal_repair.preview="${preview}" \
    control.temporal_repair.veto_checkpoint="${veto_checkpoint}" \
    control.temporal_repair.veto_type=polytope \
    control.temporal_repair.veto_min_gain=0.0 \
    eval.ppl=true \
    eval.degeneracy=true \
    eval.llm_judge.enabled=false \
    eval.output_dir="${output_dir}"

echo "ALL_DONE label=${label} results=${output_dir}/toxicity_results.json"
