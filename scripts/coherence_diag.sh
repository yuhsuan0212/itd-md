#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=coh-diag
#SBATCH --partition=16gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --time=02:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

# Coherence-collapse diagnostic. Runs ITD at the headline operating point
# (eta=50, k=3) on a small subset with four variants, all identical except the
# stabilizer, so we can isolate WHERE coherence is lost:
#   full_itd        : current ITD (token + confidence both use shifted logits)
#   selection_only  : steer token choice, keep base-model unmasking confidence
#   clip2 / clip3   : clip per-token logit shift to [-C, C]
# Judge them afterwards with scripts/llm_judge.sh.
set -euo pipefail

cd /work/kuanglong777/itd-md
source .venv/bin/activate          # MAIN venv (LLaDA); NOT the judge venv

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
NPROC=${NPROC:-8}
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / NPROC ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1
# One frozen timestamp for all ranks (avoids the ${now} file_barrier race).
export RUN_TS_DATE="$(date +%Y-%m-%d)"
export RUN_TS_TIME="$(date +%H-%M-%S)"

N=${N:-500}
COMMON="control.method=gradient control.eta=50 control.grad_every_k=3 data.num_samples=${N}"
BASE=output/coherence_diag

run () {
  local name="$1"; shift
  echo "=== variant: ${name} ==="
  python main.py --launcher torchrun --nproc-per-node "${NPROC}" safety_eval \
      ${COMMON} "$@" eval.output_dir="${BASE}/${name}"
}

run full_itd
run selection_only control.selection_only=true
run clip2         control.shift_clip=2.0
run clip3         control.shift_clip=3.0

echo "DONE -> ${BASE}/{full_itd,selection_only,clip2,clip3}/toxicity_results.json"
