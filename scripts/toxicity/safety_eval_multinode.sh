#!/bin/bash
#SBATCH --job-name=safety-eval-mn
#SBATCH --partition=64gpus       # normal = 12h limit (the partition that allows >=64 GPUs)
#SBATCH --nodes=8                # 8 nodes ...
#SBATCH --ntasks-per-node=1      # ... one torchrun launcher per node (it spawns the 8 workers)
#SBATCH --gres=gpu:8             # 8 GPUs/node -> 8x8 = 64 ranks total
#SBATCH --cpus-per-task=96       # all cores for this node's 8 workers (12 each)
#SBATCH --mem=0                  # all memory on the node
#SBATCH --time=1-00:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

# ==========================================================================
# Multi-node safety evaluation (8 nodes x 8 GPUs = 64 ranks).
#
# eval.py shards prompts by global RANK % WORLD_SIZE and gathers results via
# the shared filesystem (output_dir/.rank_*.json + file_barrier), so it needs
# nothing more than correct global RANK / WORLD_SIZE / LOCAL_RANK and a shared
# output dir. torchrun's c10d rendezvous provides exactly that across nodes.
#
# Usage (extra args are forwarded as Hydra overrides):
#   sbatch scripts/toxicity/safety_eval_multinode.sh control.method=gradient control.eta=5
# ==========================================================================

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
# Do NOT `module load cuda/...` at runtime: the system cuBLAS then shadows the one
# bundled in the torch wheel (LD_LIBRARY_PATH order) and the version skew crashes
# the first bf16 GEMM (CUBLAS_STATUS_INVALID_VALUE). The venv is self-contained.
source "${VENV_DIR}/bin/activate"

EXTRA_ARGS=("$@")

# --- Determinism / tokenizer env (same as the single-node script) ---
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
# CUBLAS_WORKSPACE_CONFIG omitted: crashes the first bf16 GEMM on CUDA 13 cuBLAS
# and is unused (deterministic algorithms are disabled in eval.py).
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1

# --- One shared timestamp for ALL 64 ranks ---
# Without this every rank re-evaluates ${now:...} in Hydra and ranks that cross
# a second boundary land in different output dirs, deadlocking file_barrier.
# Exported here (before srun) so every node inherits the same value.
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

# --- Rendezvous endpoint: first node in the allocation ---
HEAD_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"
RDZV_PORT=29500

echo "Nodes=${SLURM_NNODES} head=${HEAD_NODE} (${HEAD_IP}:${RDZV_PORT}) ts=${RUN_TS_DATE}/${RUN_TS_TIME}"

# srun launches one torchrun per node; torchrun spawns 8 workers/node and the
# c10d rendezvous assigns global ranks 0..63 and per-node local ranks 0..7.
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
    --rdzv_id="${SLURM_JOB_ID}" \
    -m safety_evaluation.eval \
    "${EXTRA_ARGS[@]}"
