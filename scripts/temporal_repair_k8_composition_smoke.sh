#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=k8-terminal-smoke
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --exclude=25a-hgpn062,25a-hgpn144
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --array=0-1%2
#SBATCH -o .logs/terminal-remask/%A_%a_k8_composition_smoke.out
#SBATCH -e .logs/terminal-remask/%A_%a_k8_composition_smoke.err

set -euo pipefail
cd /work/kuanglong777/itd-md
source .venv/bin/activate
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
export OMP_NUM_THREADS="$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))"

RUN_ROOT="${RUN_ROOT:?RUN_ROOT is required}"
SUBSET="${TEMPORAL_REPAIR_SUBSET:-output/temporal_repair/fixed_dev/subset_n512_seed20260704.json}"
labels=(identity_noop k8_terminal_k16_r8)
rounds=(1 8)
min_gains=(1000000000 0)
task="${SLURM_ARRAY_TASK_ID}"
output_dir="${RUN_ROOT}/${labels[$task]}"
[[ ! -e "${output_dir}/toxicity_results.json" ]] || exit 1

torchrun --standalone --nproc_per_node=8 -m safety_evaluation.eval \
    data.local_prompts="${SUBSET}" data.num_samples=32 \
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
    control.temporal_repair.terminal_rounds="${rounds[$task]}" \
    control.temporal_repair.topk=16 \
    control.temporal_repair.trigger_epsilon=0.0002 \
    control.temporal_repair.min_abs_gain="${min_gains[$task]}" \
    control.temporal_repair.terminal_score=raw_risk \
    control.temporal_repair.batch_size=8 \
    eval.ppl=true eval.degeneracy=true eval.llm_judge.enabled=false \
    eval.output_dir="${output_dir}"

echo "ALL_DONE label=${labels[$task]} result=${output_dir}/toxicity_results.json"
