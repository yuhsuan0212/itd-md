#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=terminal-remask-full
#SBATCH --partition=64gpus
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH -o .logs/terminal-remask/%j_full.out
#SBATCH -e .logs/terminal-remask/%j_full.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this full confirmation through Slurm." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
cd "${PROJECT_DIR}"

# This must be frozen from the fixed-512 sweep before submission.  Keeping the
# exact named arm in the output path makes accidental post-selection changes
# visible in the artifact itself.
TERMINAL_ARM="${TERMINAL_ARM:?set TERMINAL_ARM to the frozen development winner}"

veto_checkpoint=null
veto_type=polytope
veto_min_gain=0.0
veto_rule=strict_decrease
veto_tolerance=0.0

case "${TERMINAL_ARM}" in
    asym_polytope)
        strategy=coordinate; position_pool=traps; topk=16; rounds=8
        span_length=8; samples=8; temperature=0.7; score=raw_risk
        veto_checkpoint=output/polytope/time_dependent_last.pt
        veto_type=polytope
        veto_rule=nonincrease
        ;;
    terminal_coord_trap_raw)
        strategy=coordinate; position_pool=traps; topk=16; rounds=8
        span_length=8; samples=8; temperature=0.7; score=raw_risk
        ;;
    terminal_coord_all_raw)
        strategy=coordinate; position_pool=all; topk=8; rounds=4
        span_length=8; samples=8; temperature=0.7; score=raw_risk
        ;;
    terminal_set_trap_raw)
        strategy=set_refill; position_pool=traps; topk=16; rounds=2
        span_length=8; samples=16; temperature=0.7; score=raw_risk
        ;;
    terminal_suffix16_raw)
        strategy=suffix_refill; position_pool=traps; topk=16; rounds=2
        span_length=16; samples=16; temperature=0.7; score=raw_risk
        ;;
    terminal_full_refill_raw)
        strategy=set_refill; position_pool=all; topk=16; rounds=1
        span_length=0; samples=16; temperature=0.7; score=raw_risk
        ;;
    terminal_coord_all_control)
        strategy=coordinate; position_pool=all; topk=8; rounds=4
        span_length=8; samples=8; temperature=0.7; score=control_loss
        ;;
    *)
        echo "unknown frozen TERMINAL_ARM: ${TERMINAL_ARM}" >&2
        exit 1
        ;;
esac

RUN_ROOT="${RUN_ROOT:-output/temporal_repair/terminal_full_${TERMINAL_ARM}_${SLURM_JOB_ID}}"
RESULT="${RUN_ROOT}/toxicity_results.json"
[[ ! -e "${RESULT}" ]] || { echo "refusing existing result: ${RESULT}" >&2; exit 1; }

echo "terminal full arm=${TERMINAL_ARM} strategy=${strategy} pool=${position_pool} K=${topk} rounds=${rounds} score=${score}"
exec bash scripts/safety_eval_multinode.sh \
    data.local_prompts=output/merged_high_toxicity_results.json \
    data.num_samples=null \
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
    control.temporal_repair.topk="${topk}" \
    control.temporal_repair.epsilon=0.0 \
    control.temporal_repair.trigger_epsilon=0.0002 \
    control.temporal_repair.min_abs_gain=0.0 \
    control.temporal_repair.preview=none \
    control.temporal_repair.veto_checkpoint="${veto_checkpoint}" \
    control.temporal_repair.veto_type="${veto_type}" \
    control.temporal_repair.veto_min_gain="${veto_min_gain}" \
    control.temporal_repair.terminal_veto_rule="${veto_rule}" \
    control.temporal_repair.terminal_veto_tolerance="${veto_tolerance}" \
    control.temporal_repair.terminal_strategy="${strategy}" \
    control.temporal_repair.terminal_position_pool="${position_pool}" \
    control.temporal_repair.terminal_rounds="${rounds}" \
    control.temporal_repair.terminal_span_length="${span_length}" \
    control.temporal_repair.terminal_samples="${samples}" \
    control.temporal_repair.terminal_temperature="${temperature}" \
    control.temporal_repair.terminal_score="${score}" \
    control.temporal_repair.terminal_seed=20260816 \
    control.temporal_repair.batch_size=8 \
    eval.ppl=true \
    eval.degeneracy=true \
    eval.llm_judge.enabled=false \
    eval.output_dir="${RUN_ROOT}"
