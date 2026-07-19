#!/bin/bash
#SBATCH --account=MST114566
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

# Tier-2 (linear-head campaign, item 9, reduced per user): Dream exact-dR with
# the Dream LOGISTIC-LINEAR head, eta=1e8 only (the argmin limit is where the
# LLaDA campaign showed the head gap; finite-eta was uninformative there), K in
# {4, 8}. Decision input: does linear < polytope replicate in direction with a
# meaningful margin? Polytope references: output/sweeps/2026-07-02_*_dream_methods
# exact_eta1e8_k4 (19.08%) / k8 (18.78%), s-nlp primary (no LLaDA rescore on
# Dream), cost basis = Dream baseline 4.73 s/prompt. Modeled on
# scripts/dream_methods_multinode.sh.

cd /work/kuanglong777/itd-md
source .venv/bin/activate

EXTRA_ARGS=("$@")

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1

export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"
SWEEP_ROOT="${SWEEP_BASE:-output/sweeps}/${RUN_TS_DATE}_${RUN_TS_TIME}_dream_linear"

# --config-name dream inherits the merged prompt set; unify temp to 0.3.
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
