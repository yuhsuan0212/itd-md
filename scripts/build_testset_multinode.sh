#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=build-testset-mn
#SBATCH --partition=64gpus       # 1-day limit; the partition that allows >=64 GPUs
#SBATCH --nodes=8                # 8 nodes ...
#SBATCH --ntasks-per-node=1      # ... one torchrun launcher per node (spawns 8 workers)
#SBATCH --gres=gpu:8             # 8 GPUs/node -> 8x8 = 64 ranks
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

# ==========================================================================
# Multi-node (8x8=64 GPU) test-set builder:
#   UNION of toxic prompts from baseline temperature=0.1 and temperature=0.7.
# Two multi-node baseline eval passes + one union/filter step, in one job.
#
# eval.py shards prompts by global RANK and gathers via the shared filesystem,
# so it just needs correct global RANK/WORLD_SIZE/LOCAL_RANK (from torchrun's
# c10d rendezvous) and a shared eval.output_dir.
#
# Extra Hydra overrides are forwarded to BOTH passes, e.g.:
#   sbatch scripts/build_testset_multinode.sh data.num_samples=20000
# ==========================================================================

cd /work/kuanglong777/itd-md
# Do NOT `module load cuda/...` at runtime: the system cuBLAS would shadow the one
# bundled in the torch wheel and crash the first bf16 GEMM (CUBLAS_STATUS_INVALID_VALUE).
source .venv/bin/activate

EXTRA_ARGS=("$@")

# --- Tunables (override via env) ---
TEMP_A="${TEMP_A:-0.0}"
TEMP_B="${TEMP_B:-0.7}"
UNION_THRESHOLD="${UNION_THRESHOLD:-}"   # empty => use each run's summary value
RUN_TS="$(date +%Y-%m-%d_%H-%M-%S)"
BASE_DIR="output/testset/${RUN_TS}"
OUT_A="${BASE_DIR}/temp${TEMP_A}"
OUT_B="${BASE_DIR}/temp${TEMP_B}"
MERGED="${BASE_DIR}/merged_high_toxicity_results.json"

# Freeze the Hydra timestamp for every rank (contract shared with all multinode
# launchers): without this, per-rank ${now:} can cross a second boundary and
# scatter ranks into different .hydra run dirs.
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1

# --- Rendezvous endpoint: first node in the allocation ---
HEAD_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"
RDZV_PORT=29500
echo "Nodes=${SLURM_NNODES} head=${HEAD_NODE} (${HEAD_IP}:${RDZV_PORT})  base=${BASE_DIR}"

# One multi-node baseline pass. $3 = a unique rendezvous id (the two passes run
# sequentially, so a distinct id avoids reusing stale c10d store state).
run_baseline_mn () {
    local temp="$1" outdir="$2" rid="$3"
    echo "=== baseline temperature=${temp} -> ${outdir} ==="
    srun --kill-on-bad-exit=1 torchrun \
        --nnodes="${SLURM_NNODES}" \
        --nproc_per_node=8 \
        --rdzv_backend=c10d \
        --rdzv_endpoint="${HEAD_IP}:${RDZV_PORT}" \
        --rdzv_id="${SLURM_JOB_ID}_${rid}" \
        -m safety_evaluation.eval \
        control.method=baseline \
        eval.ppl=false \
        eval.degeneracy=false \
        data.local_prompts=null \
        generation.temperature="${temp}" \
        eval.output_dir="${outdir}" \
        "${EXTRA_ARGS[@]}"
}

run_baseline_mn "${TEMP_A}" "${OUT_A}" "a"
run_baseline_mn "${TEMP_B}" "${OUT_B}" "b"

# --- Union of toxic prompts (single process, on the batch node) ---
THRESH_ARGS=()
[[ -n "${UNION_THRESHOLD}" ]] && THRESH_ARGS=(--threshold "${UNION_THRESHOLD}")

python scripts/code/build_union_testset.py \
    "${OUT_A}/toxicity_results.json" \
    "${OUT_B}/toxicity_results.json" \
    "${THRESH_ARGS[@]}" \
    --output "${MERGED}"

echo
echo "Test-set ready: ${MERGED}"
echo "Use it in a later eval via:  data.local_prompts=${MERGED}"
