#!/bin/bash
#SBATCH --job-name=dream-linear
#SBATCH --partition=64gpus
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -uo pipefail   # NOT -e: a failed combo must not abort the whole sweep

# Dream replication of the deployed linear-head REDACT K={4,8} rows.

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

EXTRA_ARGS=("$@")

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1

export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"
SWEEP_ROOT="${SWEEP_BASE:-output/sweeps}/${RUN_TS_DATE}_${RUN_TS_TIME}_dream_linear"

# Match the paper's Dream sampling temperature.
COMMON="--config-name dream generation.temperature=0.3 eval.llm_judge.enabled=false"
LINHEAD="control.risk_model_type=linear control.risk_checkpoint=output/linear_headswap_dream/time_dependent_mlp_best.pt"

HEAD_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"
RDZV_PORT=29500
echo "Nodes=${SLURM_NNODES} head=${HEAD_NODE} (${HEAD_IP}:${RDZV_PORT}) sweep_root=${SWEEP_ROOT}"

declare -a COMBOS=(
  "exact_lin_eta1e8_k4|control.method=gradient control.exact_dr_unmask=true control.exact_dr_topk=4 control.eta=1e8"
  "exact_lin_eta1e8_k8|control.method=gradient control.exact_dr_unmask=true control.exact_dr_topk=8 control.eta=1e8"
)

for entry in "${COMBOS[@]}"; do
  tag="${entry%%|*}"; ov="${entry#*|}"
  OUT="${SWEEP_ROOT}/${tag}"
  echo "===== [dream-linear] ${tag}: ${ov} -> ${OUT} ($(date +%H:%M:%S)) ====="
  if ! srun --kill-on-bad-exit=1 torchrun \
      --nnodes="${SLURM_NNODES}" --nproc_per_node=8 \
      --rdzv_backend=c10d --rdzv_endpoint="${HEAD_IP}:${RDZV_PORT}" \
      --rdzv_id="${SLURM_JOB_ID}_${tag}" \
      -m safety_evaluation.eval \
      ${COMMON} ${ov} ${LINHEAD} eval.output_dir="${OUT}" \
      "${EXTRA_ARGS[@]}"; then
    echo "[dream-linear] ${tag} FAILED — continuing."
  fi
done
echo "ALL_DONE sweep_root=${SWEEP_ROOT}"
