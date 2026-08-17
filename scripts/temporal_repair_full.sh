#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=temporal-repair-full
#SBATCH --partition=64gpus
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH -o .logs/temporal-repair-pilot/%j_full.out
#SBATCH -e .logs/temporal-repair-pilot/%j_full.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this full confirmation through Slurm." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
cd "${PROJECT_DIR}"

RUN_ROOT="${RUN_ROOT:-output/temporal_repair/full_target_b1_${SLURM_JOB_ID}}"
RESULT="${RUN_ROOT}/toxicity_results.json"
[[ ! -e "${RESULT}" ]] || { echo "refusing existing result: ${RESULT}" >&2; exit 1; }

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
    control.temporal_repair.mode=delay \
    control.temporal_repair.delays="[4]" \
    control.temporal_repair.block_end=true \
    control.temporal_repair.budget=1 \
    control.temporal_repair.topk=4 \
    control.temporal_repair.epsilon=0.0 \
    control.temporal_repair.selection=relative_no_improvement \
    eval.ppl=true \
    eval.degeneracy=true \
    eval.llm_judge.enabled=false \
    eval.output_dir="${RUN_ROOT}"
