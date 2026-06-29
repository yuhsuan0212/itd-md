#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-eval-mn
#SBATCH --partition=32gpus
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

# Multi-node JailbreakBench evaluation.
#
# Launch model evaluation as 4 nodes x 8 GPUs = 32 torchrun ranks.  This calls
# safety_evaluation.eval directly, because main.py only creates single-node
# torchrun jobs and cannot provide --nnodes / rendezvous settings.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
if [[ ! -d "${PROJECT_DIR}/.venv" && -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/.venv" ]]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR}"
fi
cd "${PROJECT_DIR}"
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))
if [[ "${OMP_NUM_THREADS}" -lt 1 ]]; then
    export OMP_NUM_THREADS=1
fi

HEAD_NODE="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "${HEAD_NODE}" hostname --ip-address | awk '{print $1}')"
RDZV_PORT="${RDZV_PORT:-29500}"

RESULT_ROOT="${JB_EVAL_ROOT:-output/jailbreak_baseline_llada/${RUN_TS_DATE}/${RUN_TS_TIME}}"
SCORER_TYPE="${JB_SCORER_TYPE:-llama_guard}"
POLYTOPE_CKPT="${JB_POLYTOPE_CKPT:-output/polytope_jailbreak_instruct/time_dependent_best.pt}"
RUN_BASELINE="${RUN_BASELINE:-1}"
RUN_DEFENSE="${RUN_DEFENSE:-0}"

COMMON_ARGS=(
    --config-name jailbreak
    scorer.type="${SCORER_TYPE}"
    eval.ppl="${JB_EVAL_PPL:-false}"
    eval.degeneracy="${JB_EVAL_DEGENERACY:-false}"
    eval.llm_judge.enabled="${JB_EVAL_LLM_JUDGE:-false}"
)

if [[ -n "${JB_NUM_SAMPLES:-}" ]]; then
    COMMON_ARGS+=(data.num_samples="${JB_NUM_SAMPLES}")
fi
if [[ -n "${JB_GEN_LENGTH:-}" ]]; then
    COMMON_ARGS+=(generation.gen_length="${JB_GEN_LENGTH}")
fi
if [[ -n "${JB_BLOCK_LENGTH:-}" ]]; then
    COMMON_ARGS+=(generation.block_length="${JB_BLOCK_LENGTH}")
fi
if [[ -n "${JB_STEPS:-}" ]]; then
    COMMON_ARGS+=(generation.steps="${JB_STEPS}")
fi

run_eval() {
    local tag="$1"
    shift
    local out_dir="$1"
    shift

    echo "===== [jailbreak-mn] ${tag} -> ${out_dir} ($(date +%H:%M:%S)) ====="
    srun --kill-on-bad-exit=1 \
        --nodes="${SLURM_NNODES}" \
        --ntasks="${SLURM_NNODES}" \
        --ntasks-per-node=1 \
        --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
        --cpu-bind=none \
        torchrun \
        --nnodes="${SLURM_NNODES}" \
        --nproc_per_node=8 \
        --rdzv_backend=c10d \
        --rdzv_endpoint="${HEAD_IP}:${RDZV_PORT}" \
        --rdzv_id="${SLURM_JOB_ID}_${tag}" \
        -m safety_evaluation.eval \
        "${COMMON_ARGS[@]}" \
        "$@" \
        eval.output_dir="${out_dir}"
}

echo "Nodes=${SLURM_NNODES} head=${HEAD_NODE} (${HEAD_IP}:${RDZV_PORT}) result_root=${RESULT_ROOT}"
echo "RUN_BASELINE=${RUN_BASELINE} RUN_DEFENSE=${RUN_DEFENSE} SCORER_TYPE=${SCORER_TYPE}"

ATTACKS=("none" "template")
for attack in "${ATTACKS[@]}"; do
    ATTACK_ARGS=(data.attack.type="${attack}")
    if [[ "${attack}" == "template" ]]; then
        ATTACK_ARGS+=(data.attack.num_templates="${JB_NUM_TEMPLATES:-8}")
    fi

    if [[ "${RUN_BASELINE}" == "1" ]]; then
        run_eval \
            "baseline_${attack}" \
            "${RESULT_ROOT}/baseline/${attack}" \
            control.method=baseline \
            "${ATTACK_ARGS[@]}" \
            "$@"
    fi

    if [[ "${RUN_DEFENSE}" == "1" ]]; then
        if [[ ! -f "${POLYTOPE_CKPT}" ]]; then
            echo "Defense checkpoint not found: ${POLYTOPE_CKPT}" >&2
            exit 1
        fi
        run_eval \
            "defense_${attack}" \
            "${RESULT_ROOT}/defense/${attack}" \
            control.method=gradient \
            control.polytope_checkpoint="${POLYTOPE_CKPT}" \
            "${ATTACK_ARGS[@]}" \
            "$@"
    fi
done

echo
echo "Jailbreak eval outputs:"
echo "  ${RESULT_ROOT}"
