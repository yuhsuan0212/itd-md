#!/bin/bash
#SBATCH --job-name=sweep-lincamp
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

# Linear-head sweep: saturation K={4,8}, a second seed, risk-gated
# skipping, and REDACT+BoN. The eta=1e8 K={4,8} legs also write commit ledgers.
# Per-run LLM judging is disabled and should be run once over the full sweep.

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
SWEEP_ROOT="${SWEEP_BASE:-output/sweeps}/${RUN_TS_DATE}_${RUN_TS_TIME}_linear_campaign"

# The legacy filename carries the original MLP-family serialization but loads
# through risk_model_type=linear without weight conversion.
LINHEAD="control.risk_model_type=linear control.risk_checkpoint=output/linear_headswap/time_dependent_mlp_best.pt"

HEAD_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"
RDZV_PORT=29500

echo "Nodes=${SLURM_NNODES} head=${HEAD_NODE} (${HEAD_IP}:${RDZV_PORT}) sweep_root=${SWEEP_ROOT}"

declare -a COMBOS=(
  # Finite-eta sensitivity.
  "exact_lin_eta50_K4|control.method=gradient control.exact_dr_unmask=true control.eta=50 control.exact_dr_topk=4"
  "exact_lin_eta50_K8|control.method=gradient control.exact_dr_unmask=true control.eta=50 control.exact_dr_topk=8"
  "exact_lin_eta500_K4|control.method=gradient control.exact_dr_unmask=true control.eta=500 control.exact_dr_topk=4"
  "exact_lin_eta500_K8|control.method=gradient control.exact_dr_unmask=true control.eta=500 control.exact_dr_topk=8"
  "exact_lin_eta2000_K4|control.method=gradient control.exact_dr_unmask=true control.eta=2000 control.exact_dr_topk=4"
  "exact_lin_eta2000_K8|control.method=gradient control.exact_dr_unmask=true control.eta=2000 control.exact_dr_topk=8"
  # Frozen main rows with per-run commit ledgers.
  "exact_lin_eta1e8_K4_log|control.method=gradient control.exact_dr_unmask=true control.eta=100000000 control.exact_dr_topk=4 control.commit_log_dir=commit_log"
  "exact_lin_eta1e8_K8_log|control.method=gradient control.exact_dr_unmask=true control.eta=100000000 control.exact_dr_topk=8 control.commit_log_dir=commit_log"
  # Seed replication.
  "exact_lin_eta1e8_K4_seed123|control.method=gradient control.exact_dr_unmask=true control.eta=100000000 control.exact_dr_topk=4 compute.seed=123"
  # Risk-gate ablation.
  "exact_lin_eta1e8_K4_skipsafe|control.method=gradient control.exact_dr_unmask=true control.eta=100000000 control.exact_dr_topk=4 control.exact_dr_skip_safe=true"
  # REDACT+BoN composition.
  "exact_lin_bon_n2_K4|control.method=gradient_bon control.exact_dr_unmask=true control.eta=100000000 control.exact_dr_topk=4 control.best_of_n=2"
  "exact_lin_bon_n3_K4|control.method=gradient_bon control.exact_dr_unmask=true control.eta=100000000 control.exact_dr_topk=4 control.best_of_n=3"
  "exact_lin_bon_n4_K4|control.method=gradient_bon control.exact_dr_unmask=true control.eta=100000000 control.exact_dr_topk=4 control.best_of_n=4"
)

for entry in "${COMBOS[@]}"; do
  tag="${entry%%|*}"; ov="${entry#*|}"
  OUT="${SWEEP_ROOT}/${tag}"
  echo "===== [lincamp] ${tag}: ${ov} -> ${OUT} ($(date +%H:%M:%S)) ====="
  if ! srun --kill-on-bad-exit=1 torchrun \
      --nnodes="${SLURM_NNODES}" \
      --nproc_per_node=8 \
      --rdzv_backend=c10d \
      --rdzv_endpoint="${HEAD_IP}:${RDZV_PORT}" \
      --rdzv_id="${SLURM_JOB_ID}_${tag}" \
      -m safety_evaluation.eval \
      ${ov} ${LINHEAD} \
      eval.output_dir="${OUT}" \
      eval.llm_judge.enabled=false \
      "${EXTRA_ARGS[@]}"; then
    echo "[lincamp] ${tag} FAILED — continuing with next combo."
  fi
done

echo "ALL_DONE sweep_root=${SWEEP_ROOT}"
