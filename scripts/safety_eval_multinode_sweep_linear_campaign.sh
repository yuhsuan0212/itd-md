#!/bin/bash
#SBATCH --job-name=sweep-lincamp
#SBATCH --account=MST114566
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
# Tier-1 linear-head validation campaign (pre-registered; launched only after
# the Tier-0 kill switch passed). Exact commit-time evaluation with the
# LOGISTIC-LINEAR risk head (output/linear_headswap) everywhere:
#   1. saturation:  eta in {50, 500, 2000, 1e8} x K in {4, 8}
#      (the two eta=1e8 runs carry the commit ledger at full scale; logging is
#      proven inert and seeds match the original sweeps, so the K=4 log run
#      must reproduce output/headswap/redact_k4_linear token-for-token)
#   2. second seed of K=4 eta=1e8 (compute.seed=123)
#   3. linear+BoN: n in {2, 3, 4} at K=4 eta=1e8 (selection scorer = config
#      default s-nlp, matching the exactdr_gradient_bon sweep)
#   4. linear+skip_safe: K=4 eta=1e8
# Per-run judge OFF; judge + LLaDA-rescore the whole sweep in one pass after.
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
SWEEP_ROOT="${SWEEP_BASE:-output/sweeps}/${RUN_TS_DATE}_${RUN_TS_TIME}_linear_campaign"

LINHEAD="control.risk_model_type=linear control.risk_checkpoint=output/linear_headswap/time_dependent_mlp_best.pt"

HEAD_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"
RDZV_PORT=29500

echo "Nodes=${SLURM_NNODES} head=${HEAD_NODE} (${HEAD_IP}:${RDZV_PORT}) sweep_root=${SWEEP_ROOT}"

declare -a COMBOS=(
  # tier-1.1 saturation (finite eta)
  "exact_lin_eta50_K4|control.method=gradient control.exact_dr_unmask=true control.eta=50 control.exact_dr_topk=4"
  "exact_lin_eta50_K8|control.method=gradient control.exact_dr_unmask=true control.eta=50 control.exact_dr_topk=8"
  "exact_lin_eta500_K4|control.method=gradient control.exact_dr_unmask=true control.eta=500 control.exact_dr_topk=4"
  "exact_lin_eta500_K8|control.method=gradient control.exact_dr_unmask=true control.eta=500 control.exact_dr_topk=8"
  "exact_lin_eta2000_K4|control.method=gradient control.exact_dr_unmask=true control.eta=2000 control.exact_dr_topk=4"
  "exact_lin_eta2000_K8|control.method=gradient control.exact_dr_unmask=true control.eta=2000 control.exact_dr_topk=8"
  # tier-1.1 eta=1e8 pair with the commit ledger (relative path -> under run dir)
  "exact_lin_eta1e8_K4_log|control.method=gradient control.exact_dr_unmask=true control.eta=100000000 control.exact_dr_topk=4 control.commit_log_dir=commit_log"
  "exact_lin_eta1e8_K8_log|control.method=gradient control.exact_dr_unmask=true control.eta=100000000 control.exact_dr_topk=8 control.commit_log_dir=commit_log"
  # tier-1.2 second seed
  "exact_lin_eta1e8_K4_seed123|control.method=gradient control.exact_dr_unmask=true control.eta=100000000 control.exact_dr_topk=4 compute.seed=123"
  # tier-1.4 skip_safe
  "exact_lin_eta1e8_K4_skipsafe|control.method=gradient control.exact_dr_unmask=true control.eta=100000000 control.exact_dr_topk=4 control.exact_dr_skip_safe=true"
  # tier-1.3 linear+BoN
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
