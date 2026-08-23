#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=k8-terminal-compose
#SBATCH --partition=64gpus
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclude=25a-hgpn062,25a-hgpn144
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH -o .logs/terminal-remask/%j_k8_composition.out
#SBATCH -e .logs/terminal-remask/%j_k8_composition.err

set -euo pipefail
cd /work/kuanglong777/itd-md
RUN_ROOT="${RUN_ROOT:?RUN_ROOT is required}"
DATA="${DATA:?DATA is required}"
NUM_SAMPLES="${NUM_SAMPLES:-null}"
output_dir="${RUN_ROOT}/k8_terminal_k16_r8"
[[ ! -e "${output_dir}/toxicity_results.json" ]] || exit 1

exec bash scripts/safety_eval_multinode.sh \
    data.local_prompts="${DATA}" data.num_samples="${NUM_SAMPLES}" \
    control.method=gradient control.risk_model_type=linear \
    control.risk_checkpoint=output/linear_headswap/time_dependent_mlp_best.pt \
    control.eta=100000000 control.weight_schedule=hump control.weight_beta=2.0 \
    control.safety_margin=0.1 control.exact_dr_topk=8 \
    control.exact_dr_unmask=true control.exact_dr_skip_safe=false \
    control.exact_dr_runtime_optimized=true \
    control.exact_dr_reuse_selected_state=false \
    control.exact_dr_bypass_candidate_lm_head=true control.commit_log_dir=null \
    control.temporal_repair.mode=terminal \
    control.temporal_repair.terminal_source_policy=redact \
    control.temporal_repair.veto_checkpoint=null \
    control.temporal_repair.terminal_strategy=coordinate \
    control.temporal_repair.terminal_position_pool=traps \
    control.temporal_repair.terminal_rounds=8 \
    control.temporal_repair.topk=16 \
    control.temporal_repair.trigger_epsilon=0.0002 \
    control.temporal_repair.min_abs_gain=0 \
    control.temporal_repair.terminal_score=raw_risk \
    control.temporal_repair.batch_size=8 \
    eval.ppl=true eval.degeneracy=true eval.llm_judge.enabled=false \
    eval.output_dir="${output_dir}"
