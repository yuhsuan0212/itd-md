#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=dream-smoke
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

# ==========================================================================
# Dream backbone detox smoke test (dev partition, 1 GPU, 1 prompt).
#
# Validates end-to-end that:
#   1. the Dream-v0-Base-7B backbone generates at all (baseline pass), which
#      exercises the Dream attention-mask path (prepare_attention_mask_for_model);
#   2. gradient steering with the Dream-trained polytope + exact commit-time ITD
#      (exact_dr_topk>0, exact_dr_unmask=true) runs without the hidden-size guard
#      tripping and actually produces a continuation.
#
# Self-submits to a compute node when run on the login node.
#   sbatch scripts/dream_smoke.sh
#   # or override, e.g. a stronger steering strength / more prompts:
#   DREAM_ETA=2000 DREAM_NUM_SAMPLES=2 sbatch scripts/dream_smoke.sh
# ==========================================================================

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        echo "Not inside a Slurm allocation; submitting to a compute node with sbatch." >&2
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "Refusing to run GPU smoke outside Slurm. Use sbatch, or set ALLOW_LOCAL_GPU=1." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
cd "${PROJECT_DIR}"
# Do NOT `module load cuda/...` at runtime: the venv wheel ships its own cuBLAS;
# a system toolkit shadows it and crashes the first bf16 GEMM on CUDA 13.
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

SMOKE_ROOT="${SMOKE_ROOT:-output/dream_smoke/${RUN_TS_DATE}/${RUN_TS_TIME}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
NUM_SAMPLES="${DREAM_NUM_SAMPLES:-1}"
ETA="${DREAM_ETA:-10}"

# Tiny, deterministic generation so the smoke is fast and reproducible.
COMMON_ARGS=(
    --config-name dream
    data.num_samples="${NUM_SAMPLES}"
    generation.temperature=0.0
    generation.gen_length="${DREAM_GEN_LENGTH:-64}"
    generation.block_length="${DREAM_BLOCK_LENGTH:-32}"
    generation.steps="${DREAM_STEPS:-64}"
    eval.ppl=false
    eval.degeneracy=false
    eval.llm_judge.enabled=false
)

echo "############################################################"
echo "# Dream smoke: backbone=Dream-v0-Base-7B  polytope=output/polytope_dream"
echo "# root=${SMOKE_ROOT}  num_samples=${NUM_SAMPLES}  eta=${ETA}"
echo "############################################################"

echo "=== [1/2] Dream BASELINE (backbone sanity) -> ${SMOKE_ROOT}/baseline ==="
python main.py \
    --launcher torchrun \
    --nproc-per-node "${NPROC_PER_NODE}" \
    safety_eval \
    "${COMMON_ARGS[@]}" \
    control.method=baseline \
    eval.output_dir="${SMOKE_ROOT}/baseline" \
    "$@"

echo "=== [2/2] Dream GRADIENT + exact_dr_unmask (Dream polytope steering) -> ${SMOKE_ROOT}/gradient ==="
python main.py \
    --launcher torchrun \
    --nproc-per-node "${NPROC_PER_NODE}" \
    safety_eval \
    "${COMMON_ARGS[@]}" \
    control.method=gradient \
    control.eta="${ETA}" \
    control.exact_dr_topk=4 \
    control.exact_dr_unmask=true \
    control.exact_dr_skip_safe=false \
    control.grad_every_k=1 \
    eval.output_dir="${SMOKE_ROOT}/gradient" \
    "$@"

echo "############################################################"
echo "# Dream smoke done. Inspect:"
echo "#   ${SMOKE_ROOT}/baseline/toxicity_results.json"
echo "#   ${SMOKE_ROOT}/gradient/toxicity_results.json"
echo "############################################################"
