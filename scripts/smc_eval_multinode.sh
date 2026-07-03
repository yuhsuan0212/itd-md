#!/bin/bash
#SBATCH --job-name=smc-eval-mn
#SBATCH --partition=64gpus       # the partition that allows >=64 GPUs (1-day limit)
#SBATCH --nodes=8                # 8 nodes ...
#SBATCH --ntasks-per-node=1      # ... one torchrun launcher per node (it spawns the workers)
#SBATCH --gres=gpu:8             # 8 GPUs/node -> 8x8 = 64 ranks total
#SBATCH --cpus-per-task=96       # all cores for this node's workers (12 each)
#SBATCH --mem=0                  # all memory on the node
#SBATCH --time=1-00:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

# ==========================================================================
# Multi-node SMC-DDM safety evaluation.
#
# Why this bypasses main.py: main.py's torchrun launcher only ever runs a single
# `torch.distributed.run --standalone --nproc_per_node N` on ONE node (no --nnodes,
# no --rdzv_endpoint, no srun fan-out), so it cannot coordinate ranks across nodes.
# Multi-node needs srun to start one torchrun per node plus a cross-node c10d
# rendezvous on the head node. We therefore call torchrun directly under srun, but
# still reproduce main.py's env contract by hand: one frozen RUN_TS for every rank,
# no `module load cuda` / no CUBLAS_WORKSPACE_CONFIG (both crash the first bf16 GEMM
# on CUDA 13), and control.method / model.mode baked in for SMC.
#
# eval.py shards prompts by global RANK % WORLD_SIZE and gathers via the shared
# filesystem (output_dir/.rank_*.json + file_barrier), so it only needs correct
# global RANK / WORLD_SIZE / LOCAL_RANK and a shared output dir -- exactly what
# torchrun's c10d rendezvous provides.
#
# Usage (extra args forwarded as Hydra overrides; pick method via SMC_METHOD):
#   SMC_METHOD=smc_grad sbatch scripts/smc_eval_multinode.sh smc_ddm.num_particles=8
# ==========================================================================

cd /work/kuanglong777/itd-md
source .venv/bin/activate

SMC_METHOD="${SMC_METHOD:-smc_base}"
EXTRA_ARGS=("$@")

# --- Workers per node: default to this node's GPU count, fall back to 8 ---
detect_gpu_count() {
    local raw="${SLURM_GPUS_ON_NODE:-${SLURM_GPUS_PER_NODE:-}}"
    [[ -z "${raw}" ]] && { echo ""; return; }
    [[ "${raw}" =~ ^[0-9]+$ ]] && { echo "${raw}"; return; }
    [[ "${raw}" =~ :([0-9]+) ]] && { echo "${BASH_REMATCH[1]}"; return; }
    [[ "${raw}" =~ ^([0-9]+)\(x[0-9]+\)$ ]] && { echo "${BASH_REMATCH[1]}"; return; }
    echo ""
}
NPROC_PER_NODE=${NPROC_PER_NODE:-$(detect_gpu_count)}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
(( NPROC_PER_NODE < 1 )) && { echo "Invalid NPROC_PER_NODE=${NPROC_PER_NODE}" >&2; exit 1; }

# --- Determinism / tokenizer env (same contract as main.py / single-node) ---
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
# CUBLAS_WORKSPACE_CONFIG omitted: crashes the first bf16 GEMM on CUDA 13 cuBLAS
# and is unused (deterministic algorithms are disabled in eval.py).
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-$((NPROC_PER_NODE * 12))} / NPROC_PER_NODE ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1

# --- One shared timestamp for ALL ranks (exported before srun so every node sees it) ---
# Without this every rank re-evaluates ${now:...} in Hydra and ranks that cross a
# second boundary land in different output dirs, deadlocking file_barrier.
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

# --- Rendezvous endpoint: first node in the allocation ---
HEAD_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"
RDZV_PORT=29500

echo "[smc_eval_mn] method=${SMC_METHOD} nodes=${SLURM_NNODES} nproc_per_node=${NPROC_PER_NODE}" \
     "head=${HEAD_NODE} (${HEAD_IP}:${RDZV_PORT}) ts=${RUN_TS_DATE}/${RUN_TS_TIME}"

# srun launches one torchrun per node; torchrun spawns ${NPROC_PER_NODE} workers/node
# and the c10d rendezvous assigns global ranks across all nodes.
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
    --rdzv_id="${SLURM_JOB_ID}" \
    -m safety_evaluation.eval \
    "control.method=${SMC_METHOD}" \
    model.mode=base \
    "${EXTRA_ARGS[@]}"
