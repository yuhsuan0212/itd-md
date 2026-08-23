#!/bin/bash
#SBATCH --job-name=sweep-exactdr
#SBATCH --partition=64gpus       # 1-day limit; allows >=64 GPUs
#SBATCH --nodes=8                # 8 nodes ...
#SBATCH --ntasks-per-node=1      # ... one torchrun launcher per node (spawns 8 workers)
#SBATCH --gres=gpu:8             # 8 GPUs/node -> 8x8 = 64 ranks total
#SBATCH --cpus-per-task=96       # all cores for this node's 8 workers (12 each)
#SBATCH --mem=0                  # all memory on the node
#SBATCH --time=1-00:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -uo pipefail   # NOT -e: a single failed combo must not abort the whole sweep

# ==========================================================================
# Multi-node exact-DeltaR (commit-time ITD) sweep:
#   control.eta          in {50, 100, 500, 1000, 2000, 100000000}
#   control.exact_dr_topk in {4, 8}            (12 combos)
# with exact_dr_unmask=true (the cheap variant: re-pick only the positions being
# committed each step; grad_every_k is a no-op there, so it is NOT swept).
# This historical sweep uses the config-default polytope checkpoint. Exact-DeltaR
# itself also supports linear and MLP heads through the scalar-risk interface;
# it remains mutually exclusive with steer_topk (=0).
#
# Each combo is its own srun/torchrun (fresh 64-rank group); results under
# output/sweeps/. Per-run judge OFF; judge all combos in one pass afterwards:
#   sbatch scripts/analysis/llm_judge.sh --glob 'output/sweeps/**/toxicity_results.json'
#
# Usage:
#   sbatch --exclude=<bad-node> scripts/toxicity/safety_eval_multinode_sweep_exactdr.sh
# ==========================================================================

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "${PROJECT_DIR}"
# Do NOT `module load cuda/...` at runtime (system cuBLAS shadows the wheel's).
source .venv/bin/activate

EXTRA_ARGS=("$@")

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1

export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"
SWEEP_ROOT="${SWEEP_BASE:-output/sweeps}/${RUN_TS_DATE}_${RUN_TS_TIME}_exactdr"

HEAD_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"
RDZV_PORT=29500

echo "Nodes=${SLURM_NNODES} head=${HEAD_NODE} (${HEAD_IP}:${RDZV_PORT}) sweep_root=${SWEEP_ROOT}"

for topk in 4 8; do
  for eta in 50 100 500 1000 2000 100000000; do
    OUT="${SWEEP_ROOT}/exact_unmask_eta${eta}_K${topk}"
    echo "===== [sweep] exact_dr_topk=${topk} eta=${eta} -> ${OUT} ($(date +%H:%M:%S)) ====="
    if ! srun --kill-on-bad-exit=1 torchrun \
        --nnodes="${SLURM_NNODES}" \
        --nproc_per_node=8 \
        --rdzv_backend=c10d \
        --rdzv_endpoint="${HEAD_IP}:${RDZV_PORT}" \
        --rdzv_id="${SLURM_JOB_ID}_K${topk}_e${eta}" \
        -m safety_evaluation.eval \
        control.method=gradient \
        control.exact_dr_topk="${topk}" \
        control.exact_dr_unmask=true \
        control.eta="${eta}" \
        eval.output_dir="${OUT}" \
        eval.llm_judge.enabled=false \
        "${EXTRA_ARGS[@]}"; then
      echo "[sweep] exact_dr_topk=${topk} eta=${eta} FAILED — continuing with next combo."
    fi
  done
done

echo "ALL_DONE sweep_root=${SWEEP_ROOT}"
