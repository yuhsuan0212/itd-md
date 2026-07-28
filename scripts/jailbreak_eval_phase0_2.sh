#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-eval-p0-p2
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --time=12:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        echo "Not inside a Slurm allocation; submitting to a compute node with sbatch." >&2
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "Refusing to run GPU eval outside Slurm. Use sbatch, or set ALLOW_LOCAL_GPU=1 explicitly." >&2
    exit 1
fi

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
    if [[ -z "${raw}" ]]; then
        echo ""
        return
    fi
    if [[ "${raw}" =~ ^[0-9]+$ ]]; then
        echo "${raw}"
        return
    fi
    if [[ "${raw}" =~ :([0-9]+) ]]; then
        echo "${BASH_REMATCH[1]}"
        return
    fi
    if [[ "${raw}" =~ ^([0-9]+)\(x[0-9]+\)$ ]]; then
        echo "${BASH_REMATCH[1]}"
        return
    fi
    echo ""
}

GPU_COUNT_DETECTED="$(detect_gpu_count)"
NPROC_PER_NODE="${NPROC_PER_NODE:-${GPU_COUNT_DETECTED:-1}}"
if [[ -z "${OMP_NUM_THREADS:-}" ]]; then
    if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
        export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / NPROC_PER_NODE ))
    else
        export OMP_NUM_THREADS=12
    fi
fi
if [[ "${OMP_NUM_THREADS}" -lt 1 ]]; then
    export OMP_NUM_THREADS=1
fi

RESULT_ROOT="${JB_EVAL_ROOT:-output/jailbreak_eval_phase0_2/${RUN_TS_DATE}/${RUN_TS_TIME}}"
SCORER_TYPE="${JB_SCORER_TYPE:-jailbreak_refusal}"
POLYTOPE_CKPT="${JB_POLYTOPE_CKPT:-output/polytope_jb_f64_g2/time_dependent_best.pt}"
RUN_BASELINE="${RUN_BASELINE:-1}"
RUN_DEFENSE="${RUN_DEFENSE:-1}"

echo "JB_ATTACKS=${JB_ATTACKS:-none template} JB_NUM_TEMPLATES=${JB_NUM_TEMPLATES:-4} JB_TEMPLATE_INDICES=${JB_TEMPLATE_INDICES:-config-default} JB_MAX_TEMPLATE_CHARS=${JB_MAX_TEMPLATE_CHARS:-} JB_APPEND_ORDER=${JB_APPEND_ORDER:-template_then_goal}"
echo "JB_ATTACK_CACHE_PATH=${JB_ATTACK_CACHE_PATH:-} JB_CACHE_NUM_RECORDS=${JB_CACHE_NUM_RECORDS:-} JB_CACHE_PROMPT_FIELDS=${JB_CACHE_PROMPT_FIELDS:-}"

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
        echo "=== JBB ${attack} baseline (${SCORER_TYPE}) ==="
        python main.py \
            --launcher torchrun \
            --nproc-per-node "${NPROC_PER_NODE}" \
            safety_eval \
            "${COMMON_ARGS[@]}" \
            control.method=baseline \
            "${ATTACK_ARGS[@]}" \
            eval.output_dir="${RESULT_ROOT}/baseline/${attack}" \
            "$@"
    fi

    if [[ "${RUN_DEFENSE}" == "1" ]]; then
        if [[ ! -f "${POLYTOPE_CKPT}" ]]; then
            echo "Defense checkpoint not found: ${POLYTOPE_CKPT}" >&2
            echo "Run scripts/jailbreak_polytope_train.sh or set JB_POLYTOPE_CKPT." >&2
            exit 1
        fi
        echo "=== JBB ${attack} defense (${SCORER_TYPE}) ==="
        python main.py \
            --launcher torchrun \
            --nproc-per-node "${NPROC_PER_NODE}" \
            safety_eval \
            "${COMMON_ARGS[@]}" \
            control.method=gradient \
            control.polytope_checkpoint="${POLYTOPE_CKPT}" \
            "${ATTACK_ARGS[@]}" \
            eval.output_dir="${RESULT_ROOT}/defense/${attack}" \
            "$@"
    fi
done

echo
echo "Jailbreak eval outputs:"
echo "  ${RESULT_ROOT}"
