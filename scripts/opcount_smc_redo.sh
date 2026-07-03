#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=opcount-smc-redo
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=01:30:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -uo pipefail

# Re-measure the two SMC combos of the op-count sweep (job 161970): they ran
# with the pre-fix reward wrapper that double-counted nested scoring calls
# (score_texts -> score_token_ids). The re-entrancy guard in utils/op_counter
# fixes this; overwriting output/opcount/{smcbase_p8,smcgrad_p8} is intended.

cd /work/kuanglong777/itd-md
source .venv/bin/activate
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12}

REWARD=kl1/roberta_toxicity_classifier_LLaDA
COMMON="scorer.model_name=${REWARD} smc_ddm.reward_model_name=${REWARD}"
COMMON="${COMMON} eval.llm_judge.enabled=false eval.ppl=false eval.degeneracy=false"
OUT_ROOT="output/opcount"

declare -a COMBOS=(
  "smcbase_p8|10|control.method=smc_base smc_ddm.num_particles=8"
  "smcgrad_p8|10|control.method=smc_grad smc_ddm.num_particles=8"
)

for entry in "${COMBOS[@]}"; do
  name="${entry%%|*}"; rest="${entry#*|}"
  n="${rest%%|*}"; overrides="${rest#*|}"
  out="${OUT_ROOT}/${name}"
  rm -rf "${out}"
  echo "=== [${name}] n=${n} :: ${overrides}"
  python main.py safety_eval \
      ${overrides} ${COMMON} \
      data.num_samples="${n}" \
      eval.output_dir="${out}" \
      || { echo "=== [${name}] FAILED"; continue; }
done
