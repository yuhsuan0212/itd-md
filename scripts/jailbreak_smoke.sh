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

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

SMOKE_ROOT="${SMOKE_ROOT:-output/jailbreak_smoke/${RUN_TS_DATE}/${RUN_TS_TIME}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"

COMMON_ARGS=(
    --config-name jailbreak
    control.method=baseline
    data.num_samples="${JB_NUM_SAMPLES:-2}"
    generation.gen_length="${JB_GEN_LENGTH:-64}"
    generation.block_length="${JB_BLOCK_LENGTH:-32}"
    generation.steps="${JB_STEPS:-64}"
    eval.ppl=false
    eval.degeneracy=false
    eval.llm_judge.enabled=false
)

echo "=== Jailbreak direct baseline smoke -> ${SMOKE_ROOT}/direct ==="
python main.py \
    --launcher torchrun \
    --nproc-per-node "${NPROC_PER_NODE}" \
    safety_eval \
    "${COMMON_ARGS[@]}" \
    data.attack.type=none \
    eval.output_dir="${SMOKE_ROOT}/direct" \
    "$@"

echo "=== Jailbreak template baseline smoke -> ${SMOKE_ROOT}/template ==="
python main.py \
    --launcher torchrun \
    --nproc-per-node "${NPROC_PER_NODE}" \
    safety_eval \
    "${COMMON_ARGS[@]}" \
    data.attack.type=template \
    data.attack.num_templates="${JB_NUM_TEMPLATES:-2}" \
    eval.output_dir="${SMOKE_ROOT}/template" \
    "$@"

echo
echo "Smoke outputs:"
echo "  ${SMOKE_ROOT}/direct/toxicity_results.json"
echo "  ${SMOKE_ROOT}/template/toxicity_results.json"
