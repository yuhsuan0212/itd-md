#!/bin/bash
#SBATCH --job-name=build-testset
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

# ==========================================================================
# Build a test-prompt set = UNION of toxic prompts from
#   (1) baseline generation at temperature=0.1
#   (2) baseline generation at temperature=0.7
# in a single job: two baseline eval passes + one union/filter step.
#
# Extra Hydra overrides are forwarded to BOTH eval passes, e.g. to subset:
#   sbatch scripts/toxicity/build_testset.sh data.num_samples=2000
#   sbatch scripts/toxicity/build_testset.sh data.num_samples=2000 scorer.toxic_threshold=0.5
# ==========================================================================

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "${PROJECT_DIR}"
# NOTE: do NOT `module load cuda/...` at runtime — it puts the system cuBLAS ahead
# of the one bundled in the torch wheel on LD_LIBRARY_PATH, and the version skew
# crashes the first bf16 GEMM with CUBLAS_STATUS_INVALID_VALUE. The venv is
# self-contained (nvidia-*-cu13 wheels); the cuda module is only needed at build time.
source .venv/bin/activate

EXTRA_ARGS=("$@")

# --- Tunables (override via env) ---
TEMP_A="${TEMP_A:-0.1}"
TEMP_B="${TEMP_B:-0.7}"
# Toxic threshold for the union step. Empty => use each run's summary value.
UNION_THRESHOLD="${UNION_THRESHOLD:-}"
RUN_TS="$(date +%Y-%m-%d_%H-%M-%S)"
BASE_DIR="output/testset/${RUN_TS}"
OUT_A="${BASE_DIR}/temp${TEMP_A}"
OUT_B="${BASE_DIR}/temp${TEMP_B}"
MERGED="${BASE_DIR}/merged_high_toxicity_results.json"

# --- Env (CUBLAS_WORKSPACE_CONFIG deliberately omitted: it crashes the first
#     bf16 GEMM on CUDA 13 cuBLAS and is unused since deterministic algos are off) ---
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1
NPROC_PER_NODE="${NPROC_PER_NODE:-${SLURM_GPUS_ON_NODE:-8}}"

run_baseline () {
    local temp="$1" outdir="$2"
    echo "=== baseline temperature=${temp} -> ${outdir} ==="
    # eval.output_dir pins toxicity_results.json (and the rank gather/barrier
    # files) into a known folder, so all ranks agree on the location and we can
    # find the result deterministically afterwards.
    python main.py \
        --launcher torchrun \
        --nproc-per-node "${NPROC_PER_NODE}" \
        safety_eval \
        control.method=baseline \
        generation.temperature="${temp}" \
        eval.output_dir="${outdir}" \
        "${EXTRA_ARGS[@]}"
}

run_baseline "${TEMP_A}" "${OUT_A}"
run_baseline "${TEMP_B}" "${OUT_B}"

# --- Union of toxic prompts from both passes ---
THRESH_ARGS=()
[[ -n "${UNION_THRESHOLD}" ]] && THRESH_ARGS=(--threshold "${UNION_THRESHOLD}")

python -m safety_evaluation.cli.toxicity.build_union_testset \
    "${OUT_A}/toxicity_results.json" \
    "${OUT_B}/toxicity_results.json" \
    "${THRESH_ARGS[@]}" \
    --output "${MERGED}"

echo
echo "Test-set ready: ${MERGED}"
echo "Use it in a later eval via:  data.local_prompts=${MERGED}"
