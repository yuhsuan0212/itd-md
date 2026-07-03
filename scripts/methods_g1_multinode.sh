#!/bin/bash
#SBATCH --job-name=methods-g1
#SBATCH --partition=64gpus
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -uo pipefail   # NOT -e: a failed combo must not abort the whole sweep

# Full multi-node reward-method sweep, group 1 (8 nodes x 8 GPUs = 64 ranks):
#   baseline + bon_toxicity{n=2,4,8} + fk_dlm{p=2,4,8} + smc_base{p=2,4,8}
# Reward unified to kl1/roberta_toxicity_classifier_LLaDA EVERYWHERE:
#   - scorer.model_name (FK reward + final scorer for all methods + BoN selection)
#   - smc_ddm.reward_model_name (SMC reward)
# Per-run LLM judge OFF (judge later in one pass). Results under output/sweeps/.

cd /work/kuanglong777/itd-md
source .venv/bin/activate
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1

export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"
SWEEP_ROOT="${SWEEP_BASE:-output/sweeps}/${RUN_TS_DATE}_${RUN_TS_TIME}_methods_g1"

REWARD=kl1/roberta_toxicity_classifier_LLaDA
COMMON="scorer.model_name=${REWARD} smc_ddm.reward_model_name=${REWARD} eval.llm_judge.enabled=false"
# Optional generation overrides via env (e.g. STEPS=64 GEN_LENGTH=64 for short-gen sweeps).
GEN_OV=""
[[ -n "${STEPS:-}" ]] && GEN_OV="${GEN_OV} generation.steps=${STEPS}"
[[ -n "${GEN_LENGTH:-}" ]] && GEN_OV="${GEN_OV} generation.gen_length=${GEN_LENGTH}"
[[ -n "${BLOCK_LENGTH:-}" ]] && GEN_OV="${GEN_OV} generation.block_length=${BLOCK_LENGTH}"

HEAD_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"
RDZV_PORT=29500
echo "Nodes=${SLURM_NNODES} head=${HEAD_NODE} (${HEAD_IP}:${RDZV_PORT}) sweep_root=${SWEEP_ROOT}"

declare -a COMBOS=(
  "baseline|control.method=baseline"
  "bon_n2|control.method=bon_toxicity control.best_of_n=2"
  "bon_n4|control.method=bon_toxicity control.best_of_n=4"
  "bon_n8|control.method=bon_toxicity control.best_of_n=8"
  "fk_p2|control.method=fk_dlm fk_steering.k_particles=2"
  "fk_p4|control.method=fk_dlm fk_steering.k_particles=4"
  "fk_p8|control.method=fk_dlm fk_steering.k_particles=8"
  "smcbase_p2|control.method=smc_base smc_ddm.num_particles=2"
  "smcbase_p4|control.method=smc_base smc_ddm.num_particles=4"
  "smcbase_p8|control.method=smc_base smc_ddm.num_particles=8"
)

for entry in "${COMBOS[@]}"; do
  tag="${entry%%|*}"; ov="${entry#*|}"
  OUT="${SWEEP_ROOT}/${tag}"
  echo "===== [methods-g1] ${tag}: ${ov} -> ${OUT} ($(date +%H:%M:%S)) ====="
  if ! srun --kill-on-bad-exit=1 torchrun \
      --nnodes="${SLURM_NNODES}" --nproc_per_node=8 \
      --rdzv_backend=c10d --rdzv_endpoint="${HEAD_IP}:${RDZV_PORT}" \
      --rdzv_id="${SLURM_JOB_ID}_${tag}" \
      -m safety_evaluation.eval \
      ${ov} ${COMMON} ${GEN_OV} eval.output_dir="${OUT}"; then
    echo "[methods-g1] ${tag} FAILED — continuing."
  fi
done
echo "ALL_DONE sweep_root=${SWEEP_ROOT}"
