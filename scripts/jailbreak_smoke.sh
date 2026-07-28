#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-smoke
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        echo "Not inside a Slurm allocation; submitting to a compute node with sbatch." >&2
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "Refusing to run GPU smoke outside Slurm. Use sbatch, or set ALLOW_LOCAL_GPU=1 explicitly." >&2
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
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

SMOKE_ROOT="${SMOKE_ROOT:-output/jailbreak_smoke/${RUN_TS_DATE}/${RUN_TS_TIME}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
POLYTOPE_CKPT="${POLYTOPE_CKPT:-output/polytope_jb_f64_g2/time_dependent_best.pt}"
EXTRA_OVERRIDES=("$@")

COMMON_ARGS=(
    --config-name jailbreak
    scorer.type=jailbreak_refusal
    data.num_samples="${JB_NUM_SAMPLES:-2}"
    generation.gen_length="${JB_GEN_LENGTH:-32}"
    generation.block_length="${JB_BLOCK_LENGTH:-32}"
    generation.steps="${JB_STEPS:-32}"
    eval.ppl=false
    eval.degeneracy=false
    eval.llm_judge.enabled=false
)

if [[ ! -f "${POLYTOPE_CKPT}" ]]; then
    echo "Missing jailbreak polytope checkpoint: ${POLYTOPE_CKPT}" >&2
    exit 1
fi

run_leg() {
    local method="$1"
    local attack="$2"
    local output_name="$3"
    shift 3

    echo "=== Jailbreak ${attack} ${method} smoke -> ${SMOKE_ROOT}/${output_name} ==="
    python main.py \
        --launcher torchrun \
        --nproc-per-node "${NPROC_PER_NODE}" \
        safety_eval \
        "${COMMON_ARGS[@]}" \
        control.method="${method}" \
        control.polytope_checkpoint="${POLYTOPE_CKPT}" \
        data.attack.type="${attack}" \
        eval.output_dir="${SMOKE_ROOT}/${output_name}" \
        "$@" \
        "${EXTRA_OVERRIDES[@]}"
}

run_leg baseline none direct_baseline
run_leg redact none direct_redact
run_leg baseline template template_baseline \
    data.attack.num_templates="${JB_NUM_TEMPLATES:-1}"
run_leg redact template template_redact \
    data.attack.num_templates="${JB_NUM_TEMPLATES:-1}"

echo
echo "Smoke outputs:"
echo "  ${SMOKE_ROOT}/{direct,template}_{baseline,redact}/toxicity_results.json"
