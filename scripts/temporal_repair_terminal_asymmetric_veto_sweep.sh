#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=terminal-asym-veto
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --exclude=25a-hgpn144
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --array=0-1%2
#SBATCH -o .logs/terminal-remask/%A_%a_asym_veto.out
#SBATCH -e .logs/terminal-remask/%A_%a_asym_veto.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p .logs/terminal-remask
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
NUM_SAMPLES="${TEMPORAL_REPAIR_NUM_SAMPLES:-null}"
RUN_ROOT="${RUN_ROOT:-output/temporal_repair/terminal_asym_veto_${SLURM_ARRAY_JOB_ID}}"

labels=(asym_polytope asym_mlp)
veto_types=(polytope mlp)
veto_checkpoints=(
    output/polytope/time_dependent_last.pt
    output/mlp_headswap/time_dependent_mlp_best.pt
)

task="${SLURM_ARRAY_TASK_ID}"
label="${labels[$task]}"
output_dir="${RUN_ROOT}/${label}"
mkdir -p "${output_dir}"

echo "terminal asymmetric veto arm=${label} veto_type=${veto_types[$task]} n=${NUM_SAMPLES}"
torchrun --standalone --nproc_per_node=8 -m safety_evaluation.eval \
    data.local_prompts="${SUBSET}" \
    data.num_samples="${NUM_SAMPLES}" \
    control.method=gradient \
    control.risk_model_type=linear \
    control.risk_checkpoint=output/linear_headswap/time_dependent_mlp_best.pt \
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
    control.temporal_repair.mode=terminal \
    control.temporal_repair.delays="[4]" \
    control.temporal_repair.block_end=false \
    control.temporal_repair.budget=1 \
    control.temporal_repair.topk=16 \
    control.temporal_repair.trigger_epsilon=0.0002 \
    control.temporal_repair.min_abs_gain=0.0 \
    control.temporal_repair.preview=none \
    control.temporal_repair.veto_checkpoint="${veto_checkpoints[$task]}" \
    control.temporal_repair.veto_type="${veto_types[$task]}" \
    control.temporal_repair.veto_min_gain=0.0 \
    control.temporal_repair.terminal_veto_rule=nonincrease \
    control.temporal_repair.terminal_veto_tolerance=0.0 \
    control.temporal_repair.terminal_strategy=coordinate \
    control.temporal_repair.terminal_position_pool=traps \
    control.temporal_repair.terminal_rounds=8 \
    control.temporal_repair.terminal_span_length=8 \
    control.temporal_repair.terminal_samples=8 \
    control.temporal_repair.terminal_temperature=0.7 \
    control.temporal_repair.terminal_score=raw_risk \
    control.temporal_repair.terminal_seed=20260816 \
    control.temporal_repair.batch_size=8 \
    eval.ppl=true \
    eval.degeneracy=true \
    eval.llm_judge.enabled=false \
    eval.output_dir="${output_dir}"

echo "ALL_DONE label=${label} results=${output_dir}/toxicity_results.json"
