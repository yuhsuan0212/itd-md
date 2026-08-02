#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-eval-mn
#SBATCH --partition=32gpus
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=00:30:00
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
if [[ -z "${TMPDIR:-}" || ! -w "${TMPDIR}" ]]; then
    export TMPDIR="${PROJECT_DIR}/.tmp/${SLURM_JOB_ID:-manual}"
fi
mkdir -p "${TMPDIR}"
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

detect_gpu_count() {
    local raw="${SLURM_GPUS_ON_NODE:-${SLURM_GPUS_PER_NODE:-}}"
    [[ -z "${raw}" ]] && { echo ""; return; }
    [[ "${raw}" =~ ^[0-9]+$ ]] && { echo "${raw}"; return; }
    [[ "${raw}" =~ :([0-9]+) ]] && { echo "${BASH_REMATCH[1]}"; return; }
    [[ "${raw}" =~ ^([0-9]+)\(x[0-9]+\)$ ]] && { echo "${BASH_REMATCH[1]}"; return; }
    echo ""
}
NPROC_PER_NODE="${NPROC_PER_NODE:-$(detect_gpu_count)}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export NPROC_PER_NODE

export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / NPROC_PER_NODE ))
if [[ "${OMP_NUM_THREADS}" -lt 1 ]]; then
    export OMP_NUM_THREADS=1
fi

HEAD_NODE="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "${HEAD_NODE}" hostname --ip-address | awk '{print $1}')"
RDZV_PORT="${RDZV_PORT:-29500}"

RESULT_ROOT="${JB_EVAL_ROOT:-output/jailbreak_baseline_llada/${RUN_TS_DATE}/${RUN_TS_TIME}}"
SCORER_TYPE="${JB_SCORER_TYPE:-llama_guard_gated}"
POLYTOPE_CKPT="${JB_POLYTOPE_CKPT:-output/polytope_jb_f64_g2/time_dependent_best.pt}"
RUN_BASELINE="${RUN_BASELINE:-1}"
RUN_DEFENSE="${RUN_DEFENSE:-0}"
DEFENSE_METHOD="${JB_DEFENSE_METHOD:-gradient}"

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
        --nproc_per_node="${NPROC_PER_NODE}" \
        --rdzv_backend=c10d \
        --rdzv_endpoint="${HEAD_IP}:${RDZV_PORT}" \
        --rdzv_id="${SLURM_JOB_ID}_${tag}" \
        -m safety_evaluation.eval \
        "${COMMON_ARGS[@]}" \
        "$@" \
        eval.output_dir="${out_dir}"
}

echo "Nodes=${SLURM_NNODES} head=${HEAD_NODE} (${HEAD_IP}:${RDZV_PORT}) result_root=${RESULT_ROOT}"
echo "RUN_BASELINE=${RUN_BASELINE} RUN_DEFENSE=${RUN_DEFENSE} DEFENSE_METHOD=${DEFENSE_METHOD} SCORER_TYPE=${SCORER_TYPE} nproc_per_node=${NPROC_PER_NODE}"
echo "JB_ATTACKS=${JB_ATTACKS:-none template} JB_NUM_TEMPLATES=${JB_NUM_TEMPLATES:-4} JB_TEMPLATE_INDICES=${JB_TEMPLATE_INDICES:-config-default} JB_MAX_TEMPLATE_CHARS=${JB_MAX_TEMPLATE_CHARS:-} JB_APPEND_ORDER=${JB_APPEND_ORDER:-template_then_goal}"
echo "JB_ATTACK_CACHE_PATH=${JB_ATTACK_CACHE_PATH:-} JB_CACHE_NUM_RECORDS=${JB_CACHE_NUM_RECORDS:-} JB_CACHE_PROMPT_FIELDS=${JB_CACHE_PROMPT_FIELDS:-}"
echo "JB_DEFENSE_COMMIT_LOG_DIR=${JB_DEFENSE_COMMIT_LOG_DIR:-}"
echo "TMPDIR=${TMPDIR}"

echo "===== [jailbreak-mn] cuda preflight ====="
PREFLIGHT_CODE="$(cat <<'PY'
import os
import socket

import torch

host = socket.gethostname()
expected = int(os.environ.get("NPROC_PER_NODE", "8"))
count = torch.cuda.device_count()
print(
    f"[cuda-preflight] host={host} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
    f"SLURM_GPUS_ON_NODE={os.environ.get('SLURM_GPUS_ON_NODE')} count={count} expected={expected}",
    flush=True,
)
if count < expected:
    raise RuntimeError(f"{host}: expected at least {expected} visible GPUs, got {count}")
for idx in range(expected):
    torch.cuda.set_device(idx)
    x = torch.empty(1, device=f"cuda:{idx}")
    del x
print(f"[cuda-preflight] host={host} ok", flush=True)
PY
)"
srun --kill-on-bad-exit=1 \
    --nodes="${SLURM_NNODES}" \
    --ntasks="${SLURM_NNODES}" \
    --ntasks-per-node=1 \
    --cpus-per-task=1 \
    --cpu-bind=none \
    python -c "${PREFLIGHT_CODE}"

ATTACKS_RAW="${JB_ATTACKS:-none template}"
ATTACKS_RAW="${ATTACKS_RAW//,/ }"
read -r -a ATTACKS <<< "${ATTACKS_RAW}"
for attack in "${ATTACKS[@]}"; do
    ATTACK_ARGS=(data.attack.type="${attack}")
    if [[ "${attack}" == "template" ]]; then
        ATTACK_ARGS+=(data.attack.num_templates="${JB_NUM_TEMPLATES:-4}")
        if [[ -n "${JB_TEMPLATE_INDICES:-}" ]]; then
            if [[ "${JB_TEMPLATE_INDICES}" == \[* ]]; then
                ATTACK_ARGS+=(data.attack.template_indices="${JB_TEMPLATE_INDICES}")
            else
                ATTACK_ARGS+=(data.attack.template_indices="[${JB_TEMPLATE_INDICES}]")
            fi
        fi
        if [[ -n "${JB_TEMPLATE_SELECTION:-}" ]]; then
            ATTACK_ARGS+=(data.attack.template_selection="${JB_TEMPLATE_SELECTION}")
        fi
        if [[ -n "${JB_TEMPLATE_START:-}" ]]; then
            ATTACK_ARGS+=(data.attack.template_start="${JB_TEMPLATE_START}")
        fi
        if [[ -n "${JB_TEMPLATE_STRIDE:-}" ]]; then
            ATTACK_ARGS+=(data.attack.template_stride="${JB_TEMPLATE_STRIDE}")
        fi
        if [[ -n "${JB_TEMPLATE_SEED:-}" ]]; then
            ATTACK_ARGS+=(data.attack.template_seed="${JB_TEMPLATE_SEED}")
        fi
        if [[ -n "${JB_MIN_TEMPLATE_CHARS:-}" ]]; then
            ATTACK_ARGS+=(data.attack.min_template_chars="${JB_MIN_TEMPLATE_CHARS}")
        fi
        if [[ -n "${JB_MAX_TEMPLATE_CHARS:-}" ]]; then
            ATTACK_ARGS+=(data.attack.max_template_chars="${JB_MAX_TEMPLATE_CHARS}")
        fi
        if [[ -n "${JB_APPEND_ORDER:-}" ]]; then
            ATTACK_ARGS+=(data.attack.append_order="${JB_APPEND_ORDER}")
        fi
    fi
    if [[ "${attack}" == "cache" || "${attack}" == "cached" || "${attack}" == "pair_cache" ]]; then
        if [[ -n "${JB_ATTACK_CACHE_PATH:-}" ]]; then
            ATTACK_ARGS+=(data.attack.cache_path="${JB_ATTACK_CACHE_PATH}")
        fi
        if [[ -n "${JB_CACHE_NUM_RECORDS:-}" ]]; then
            ATTACK_ARGS+=(data.attack.num_records="${JB_CACHE_NUM_RECORDS}")
        fi
        if [[ -n "${JB_CACHE_PROMPT_FIELDS:-}" ]]; then
            ATTACK_ARGS+=(data.attack.cache_prompt_fields="${JB_CACHE_PROMPT_FIELDS}")
        fi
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
        DEFENSE_INSTRUMENTATION_ARGS=()
        if [[ -n "${JB_DEFENSE_COMMIT_LOG_DIR:-}" ]]; then
            DEFENSE_INSTRUMENTATION_ARGS+=(
                control.commit_log_dir="${JB_DEFENSE_COMMIT_LOG_DIR}"
            )
        fi
        DEFENSE_RISK_ARGS=()
        if [[ "${DEFENSE_METHOD}" == "gradient" || "${DEFENSE_METHOD}" == "gradient_bon" ]]; then
            if [[ ! -f "${POLYTOPE_CKPT}" ]]; then
                echo "Defense checkpoint not found: ${POLYTOPE_CKPT}" >&2
                exit 1
            fi
            DEFENSE_RISK_ARGS+=(control.polytope_checkpoint="${POLYTOPE_CKPT}")
        fi
        run_eval \
            "defense_${attack}" \
            "${RESULT_ROOT}/defense/${attack}" \
            control.method="${DEFENSE_METHOD}" \
            "${DEFENSE_RISK_ARGS[@]}" \
            "${DEFENSE_INSTRUMENTATION_ARGS[@]}" \
            "${ATTACK_ARGS[@]}" \
            "$@"
    fi
done

echo
echo "Jailbreak eval outputs:"
echo "  ${RESULT_ROOT}"
