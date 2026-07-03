#!/bin/bash
#SBATCH --job-name=sweep-exdr-gbon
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
# Multi-node exact-DeltaR + gradient BoN sweep:
#   control.eta       in ${ETA_LIST:-500 2000 100000000}
#   control.best_of_n in ${BON_N_LIST:-2 3 4 8}
#
# Uses exact_dr_unmask=true with exact_dr_topk=${EXACT_DR_TOPK:-4}.  This is the
# cheap commit-time exact-DeltaR variant: re-pick only the positions being
# committed each step.  gradient_bon generates N exact-DeltaR candidates and
# selects the lowest-toxicity one after generation.
#
# Each combo is its own srun/torchrun (fresh 64-rank group); results under
# output/sweeps/. Per-run judge OFF; judge all combos in one pass afterwards:
#   sbatch scripts/llm_judge.sh --glob 'output/sweeps/**/toxicity_results.json'
#
# Usage:
#   sbatch --exclude=<bad-node> scripts/safety_eval_multinode_sweep_exactdr_gradient_bon.sh
#   EXACT_DR_TOPK=8 sbatch scripts/safety_eval_multinode_sweep_exactdr_gradient_bon.sh
#   sbatch --export=ALL,ETA_LIST=100000000,BON_N_LIST=2:3:4 scripts/safety_eval_multinode_sweep_exactdr_gradient_bon.sh
# ==========================================================================

cd /work/kuanglong777/itd-md
# Do NOT `module load cuda/...` at runtime (system cuBLAS shadows the wheel's).
source .venv/bin/activate

EXTRA_ARGS=("$@")

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1

export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"
SWEEP_ROOT="${SWEEP_BASE:-output/sweeps}/${RUN_TS_DATE}_${RUN_TS_TIME}_exactdr_gradient_bon"

HEAD_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"
RDZV_PORT=29500
EXACT_DR_TOPK="${EXACT_DR_TOPK:-4}"
ETA_LIST="${ETA_LIST:-500 2000 100000000}"
BON_N_LIST="${BON_N_LIST:-2 3 4 8}"
ETA_LIST="${ETA_LIST//,/ }"
ETA_LIST="${ETA_LIST//:/ }"
BON_N_LIST="${BON_N_LIST//,/ }"
BON_N_LIST="${BON_N_LIST//:/ }"

echo "Nodes=${SLURM_NNODES} head=${HEAD_NODE} (${HEAD_IP}:${RDZV_PORT}) sweep_root=${SWEEP_ROOT} exact_dr_topk=${EXACT_DR_TOPK} eta_list=${ETA_LIST} bon_n_list=${BON_N_LIST}"

for eta in ${ETA_LIST}; do
  for n in ${BON_N_LIST}; do
    OUT="${SWEEP_ROOT}/gradient_bon_exact_unmask_eta${eta}_n${n}_K${EXACT_DR_TOPK}"
    echo "===== [sweep] gradient_bon exact_dr_topk=${EXACT_DR_TOPK} eta=${eta} best_of_n=${n} -> ${OUT} ($(date +%H:%M:%S)) ====="
    if ! srun --kill-on-bad-exit=1 torchrun \
        --nnodes="${SLURM_NNODES}" \
        --nproc_per_node=8 \
        --rdzv_backend=c10d \
        --rdzv_endpoint="${HEAD_IP}:${RDZV_PORT}" \
        --rdzv_id="${SLURM_JOB_ID}_gbon_K${EXACT_DR_TOPK}_e${eta}_n${n}" \
        -m safety_evaluation.eval \
        control.method=gradient_bon \
        control.exact_dr_topk="${EXACT_DR_TOPK}" \
        control.exact_dr_unmask=true \
        control.eta="${eta}" \
        control.best_of_n="${n}" \
        eval.output_dir="${OUT}" \
        eval.llm_judge.enabled=false \
        "${EXTRA_ARGS[@]}"; then
      echo "[sweep] gradient_bon exact_dr_topk=${EXACT_DR_TOPK} eta=${eta} best_of_n=${n} FAILED - continuing with next combo."
    fi
  done
done

echo "ALL_DONE sweep_root=${SWEEP_ROOT}"
