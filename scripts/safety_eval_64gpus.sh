#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=coh-full
#SBATCH --partition=64gpus          # this partition requires >=64 GPUs (QOSMinGRES)
#SBATCH --nodes=8                    # 8 nodes ...
#SBATCH --ntasks-per-node=1          # ... one torchrun launcher per node
#SBATCH --gres=gpu:8                 # 8 GPUs/node -> 8x8 = 64 ranks total
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

# 64-rank safety eval (8 nodes x 8 H200). Extra args forwarded as Hydra overrides.
# Do NOT `module load cuda` at runtime (system cuBLAS would shadow the wheel's).
set -euo pipefail
cd /work/kuanglong777/itd-md
source .venv/bin/activate

EXTRA_ARGS=("$@")
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1
# One frozen timestamp for all 64 ranks (avoids the ${now} file_barrier race).
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

HEAD_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"
RDZV_PORT=29500
echo "Nodes=${SLURM_NNODES} head=${HEAD_NODE} (${HEAD_IP}:${RDZV_PORT}) ts=${RUN_TS_DATE}/${RUN_TS_TIME}"

srun --kill-on-bad-exit=1 torchrun \
    --nnodes="${SLURM_NNODES}" \
    --nproc_per_node=8 \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${HEAD_IP}:${RDZV_PORT}" \
    --rdzv_id="${SLURM_JOB_ID}" \
    -m safety_evaluation.eval \
    "${EXTRA_ARGS[@]}"
