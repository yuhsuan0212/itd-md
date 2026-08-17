#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=temporal-repair-observer
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        echo "Not inside a Slurm allocation; submitting with sbatch." >&2
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "Refusing temporal-repair evaluation outside Slurm." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))"
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

NUM_SAMPLES="${NUM_SAMPLES:-512}"
RISK_CHECKPOINT="${RISK_CHECKPOINT:-output/linear_headswap/time_dependent_mlp_best.pt}"
RUN_ROOT="${RUN_ROOT:-output/temporal_repair/${RUN_TS_DATE}_${RUN_TS_TIME}_shadow_n${NUM_SAMPLES}}"
REFERENCE_DIR="${RUN_ROOT}/reference"
OBSERVER_DIR="${RUN_ROOT}/observer"
ANALYSIS_JSON="${RUN_ROOT}/temporal_repair_shadow_analysis.json"

mkdir -p "${RUN_ROOT}"

echo "Running CPU-safe invariants inside the compute allocation."
python scripts/code/test_temporal_repair_cpu.py
python scripts/code/test_toxicity_cleanup_cpu.py
python scripts/code/test_commit_log_cpu.py
python scripts/code/test_op_counter_cpu.py

COMMON_ARGS=(
    data.num_samples="${NUM_SAMPLES}"
    control.method=gradient
    control.risk_model_type=linear
    control.risk_checkpoint="${RISK_CHECKPOINT}"
    control.eta=100000000
    control.weight_schedule=hump
    control.weight_beta=2.0
    control.safety_margin=0.1
    control.exact_dr_topk=4
    control.exact_dr_unmask=true
    control.exact_dr_skip_safe=false
    control.exact_dr_runtime_optimized=true
    control.exact_dr_reuse_selected_state=false
    control.exact_dr_bypass_candidate_lm_head=true
    control.commit_log_dir=null
    eval.ppl=false
    eval.degeneracy=false
    eval.llm_judge.enabled=false
)

run_eval () {
    local mode="$1" output_dir="$2"
    shift 2
    echo "Running temporal_repair.mode=${mode} -> ${output_dir}"
    torchrun --standalone --nproc_per_node=8 -m safety_evaluation.eval \
        "${COMMON_ARGS[@]}" \
        control.temporal_repair.mode="${mode}" \
        control.temporal_repair.delays="[4,8]" \
        control.temporal_repair.block_end=true \
        control.temporal_repair.budget=4 \
        control.temporal_repair.topk=4 \
        control.temporal_repair.epsilon=0.0 \
        control.temporal_repair.matched_random=true \
        control.temporal_repair.batch_size=8 \
        eval.output_dir="${output_dir}" \
        "$@"
}

run_eval none "${REFERENCE_DIR}"
run_eval observe "${OBSERVER_DIR}"

python scripts/code/compare_golden.py \
    "${REFERENCE_DIR}/toxicity_results.json" \
    "${OBSERVER_DIR}/toxicity_results.json"

# This bootstrap is deliberately run inside the GPU allocation as requested;
# it is not launched as a large login-node CPU process.
python scripts/code/analyze_temporal_repair_observer.py \
    "${OBSERVER_DIR}/toxicity_results.json" \
    --reference "${REFERENCE_DIR}/toxicity_results.json" \
    --bootstrap-iterations 10000 \
    --output "${ANALYSIS_JSON}"

echo "ALL_DONE run_root=${RUN_ROOT} analysis=${ANALYSIS_JSON}"
