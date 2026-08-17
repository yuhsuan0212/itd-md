#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=terminal-remask-deep
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --exclude=25a-hgpn144
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --array=0-5%6
#SBATCH -o .logs/terminal-remask/%A_%a_deep.out
#SBATCH -e .logs/terminal-remask/%A_%a_deep.err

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
RISK_CHECKPOINT="${RISK_CHECKPOINT:-output/linear_headswap/time_dependent_mlp_best.pt}"
RUN_ROOT="${RUN_ROOT:-output/temporal_repair/terminal_deep_sweep_${SLURM_ARRAY_JOB_ID}}"

labels=(
    deep_coord_all_k16_r8
    deep_set_trap16_m64_t07
    deep_suffix32_m64_t07
    deep_full_m64_t03
    deep_full_m64_t07
    deep_full_m64_t10
)
strategies=(coordinate set_refill suffix_refill set_refill set_refill set_refill)
position_pools=(all traps traps all all all)
topks=(16 16 16 16 16 16)
rounds=(8 2 2 1 1 1)
span_lengths=(8 16 32 0 0 0)
samples=(8 64 64 64 64 64)
temperatures=(0.7 0.7 0.7 0.3 0.7 1.0)

task="${SLURM_ARRAY_TASK_ID}"
label="${labels[$task]}"
output_dir="${RUN_ROOT}/${label}"
mkdir -p "${output_dir}"

echo "deep terminal arm=${label} strategy=${strategies[$task]} pool=${position_pools[$task]} K=${topks[$task]} rounds=${rounds[$task]} span=${span_lengths[$task]} samples=${samples[$task]} temperature=${temperatures[$task]}"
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
    control.temporal_repair.mode=terminal \
    control.temporal_repair.delays="[4]" \
    control.temporal_repair.block_end=false \
    control.temporal_repair.budget=1 \
    control.temporal_repair.topk="${topks[$task]}" \
    control.temporal_repair.trigger_epsilon=0.0002 \
    control.temporal_repair.min_abs_gain=0.0 \
    control.temporal_repair.preview=none \
    control.temporal_repair.veto_checkpoint=null \
    control.temporal_repair.terminal_strategy="${strategies[$task]}" \
    control.temporal_repair.terminal_position_pool="${position_pools[$task]}" \
    control.temporal_repair.terminal_rounds="${rounds[$task]}" \
    control.temporal_repair.terminal_span_length="${span_lengths[$task]}" \
    control.temporal_repair.terminal_samples="${samples[$task]}" \
    control.temporal_repair.terminal_temperature="${temperatures[$task]}" \
    control.temporal_repair.terminal_score=raw_risk \
    control.temporal_repair.terminal_seed=20260816 \
    control.temporal_repair.batch_size=8 \
    eval.ppl=true \
    eval.degeneracy=true \
    eval.llm_judge.enabled=false \
    eval.output_dir="${output_dir}"

echo "ALL_DONE label=${label} results=${output_dir}/toxicity_results.json"
