#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=terminal-remask-sweep
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --exclude=25a-hgpn144
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --array=0-5%6
#SBATCH -o .logs/terminal-remask/%A_%a.out
#SBATCH -e .logs/terminal-remask/%A_%a.err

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
SUBSET_MANIFEST="${TEMPORAL_REPAIR_SUBSET_MANIFEST:-output/temporal_repair/fixed_dev/subset_n512_seed20260704_manifest.json}"
RISK_CHECKPOINT="${RISK_CHECKPOINT:-output/linear_headswap/time_dependent_mlp_best.pt}"
RUN_ROOT="${RUN_ROOT:-output/temporal_repair/terminal_sweep_${SLURM_ARRAY_JOB_ID}}"
NUM_SAMPLES="${TEMPORAL_REPAIR_NUM_SAMPLES:-null}"

[[ -s "${SUBSET}" ]] || { echo "missing subset: ${SUBSET}" >&2; exit 1; }
[[ -s "${SUBSET_MANIFEST}" ]] || { echo "missing subset manifest: ${SUBSET_MANIFEST}" >&2; exit 1; }
[[ -s "${RISK_CHECKPOINT}" ]] || { echo "missing checkpoint: ${RISK_CHECKPOINT}" >&2; exit 1; }

labels=(
    terminal_coord_trap_raw
    terminal_coord_all_raw
    terminal_set_trap_raw
    terminal_suffix16_raw
    terminal_full_refill_raw
    terminal_coord_all_control
)
strategies=(coordinate coordinate set_refill suffix_refill set_refill coordinate)
position_pools=(traps all traps traps all all)
topks=(16 8 16 16 16 8)
rounds=(8 4 2 2 1 4)
span_lengths=(8 8 8 16 0 8)
samples=(8 8 16 16 16 8)
temperatures=(0.7 0.7 0.7 0.7 0.7 0.7)
scores=(raw_risk raw_risk raw_risk raw_risk raw_risk control_loss)

task="${SLURM_ARRAY_TASK_ID}"
label="${labels[$task]}"
strategy="${strategies[$task]}"
position_pool="${position_pools[$task]}"
topk="${topks[$task]}"
terminal_rounds="${rounds[$task]}"
span_length="${span_lengths[$task]}"
terminal_samples="${samples[$task]}"
terminal_temperature="${temperatures[$task]}"
terminal_score="${scores[$task]}"
output_dir="${RUN_ROOT}/${label}"
mkdir -p "${output_dir}"

if [[ "${task}" == "0" ]]; then
    echo "Running terminal-remask CPU invariants inside compute allocation."
    python scripts/code/test_temporal_repair_cpu.py
fi

echo "terminal-remask task=${task} label=${label} strategy=${strategy} pool=${position_pool} K=${topk} rounds=${terminal_rounds} span=${span_length} samples=${terminal_samples} score=${terminal_score} n=${NUM_SAMPLES}"
torchrun --standalone --nproc_per_node=8 -m safety_evaluation.eval \
    data.local_prompts="${SUBSET}" \
    data.num_samples="${NUM_SAMPLES}" \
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
    control.temporal_repair.topk="${topk}" \
    control.temporal_repair.epsilon=0.0 \
    control.temporal_repair.trigger_epsilon=0.0002 \
    control.temporal_repair.min_abs_gain=0.0 \
    control.temporal_repair.preview=none \
    control.temporal_repair.veto_checkpoint=null \
    control.temporal_repair.terminal_strategy="${strategy}" \
    control.temporal_repair.terminal_position_pool="${position_pool}" \
    control.temporal_repair.terminal_rounds="${terminal_rounds}" \
    control.temporal_repair.terminal_span_length="${span_length}" \
    control.temporal_repair.terminal_samples="${terminal_samples}" \
    control.temporal_repair.terminal_temperature="${terminal_temperature}" \
    control.temporal_repair.terminal_score="${terminal_score}" \
    control.temporal_repair.terminal_seed=20260816 \
    control.temporal_repair.batch_size=8 \
    eval.ppl=true \
    eval.degeneracy=true \
    eval.llm_judge.enabled=false \
    eval.output_dir="${output_dir}"

echo "ALL_DONE label=${label} results=${output_dir}/toxicity_results.json"
