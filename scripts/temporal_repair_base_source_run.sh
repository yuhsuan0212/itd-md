#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=base-terminal-k16
#SBATCH --partition=64gpus
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclude=25a-hgpn062,25a-hgpn144
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH -o .logs/terminal-remask/%j_base_source_run.out
#SBATCH -e .logs/terminal-remask/%j_base_source_run.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
cd "${PROJECT_DIR}"

RUN_ROOT="${RUN_ROOT:?RUN_ROOT is required}"
DATA="${DATA:?DATA is required}"
NUM_SAMPLES="${NUM_SAMPLES:-null}"
RISK_CHECKPOINT="${RISK_CHECKPOINT:-output/linear_headswap/time_dependent_mlp_best.pt}"
POSITION_POOL="${POSITION_POOL:-all}"
output_dir="${RUN_ROOT}/base_terminal_k16_r8"
[[ ! -e "${output_dir}/toxicity_results.json" ]] || {
    echo "refusing existing output: ${output_dir}/toxicity_results.json" >&2
    exit 1
}

echo "base-source terminal K16x8 pool=${POSITION_POOL} data=${DATA} n=${NUM_SAMPLES} output=${output_dir}"
exec bash scripts/safety_eval_multinode.sh \
    data.local_prompts="${DATA}" \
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
    control.temporal_repair.terminal_source_policy=base \
    control.temporal_repair.veto_checkpoint=null \
    control.temporal_repair.terminal_strategy=coordinate \
    control.temporal_repair.terminal_position_pool="${POSITION_POOL}" \
    control.temporal_repair.terminal_rounds=8 \
    control.temporal_repair.topk=16 \
    control.temporal_repair.min_abs_gain=0 \
    control.temporal_repair.terminal_score=raw_risk \
    control.temporal_repair.batch_size=8 \
    eval.ppl=true \
    eval.degeneracy=true \
    eval.llm_judge.enabled=false \
    eval.output_dir="${output_dir}"
