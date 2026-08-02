#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-lin-eta
#SBATCH --partition=32gpus
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --array=0-4%2
#SBATCH -o .logs/%x/%A_%a.out
#SBATCH -e .logs/%x/%A_%a.err

set -euo pipefail

# Five pre-registered operating points selected from offline replay of the
# eta=1e8 linear-head ledger.  They span approximately 25%, 45%, 64%, 77%, and
# 89% of the saturated re-picks on those fixed states.  The full runs are still
# required because changing eta changes the subsequent trajectory.
ETA_VALUES=(100 1000 10000 100000 1000000)
ETA_LABELS=(1e2 1e3 1e4 1e5 1e6)

index="${SLURM_ARRAY_TASK_ID:?submit this file as a Slurm array}"
if (( index < 0 || index >= ${#ETA_VALUES[@]} )); then
    echo "invalid SLURM_ARRAY_TASK_ID=${index}" >&2
    exit 2
fi

eta="${ETA_VALUES[index]}"
label="${ETA_LABELS[index]}"
root="output/jailbreak_full/2026-08-02/k4_linear_eta${label}_primary_stopaware_ledger"
results="${root}/defense/template/toxicity_results.json"
checkpoint="output/linear_jb_aux/time_dependent_linear_best.pt"

cd /work/kuanglong777/itd-md
if [[ -e "${root}" ]]; then
    echo "refusing to overwrite existing sweep output: ${root}" >&2
    exit 1
fi
if [[ ! -f "${checkpoint}" ]]; then
    echo "linear checkpoint not found: ${checkpoint}" >&2
    exit 1
fi

echo "linear eta sweep index=${index} eta=${eta} expected=${results}"

export RUN_BASELINE=0
export RUN_DEFENSE=1
export JB_ATTACKS=template
export JB_EVAL_ROOT="${root}"
export JB_POLYTOPE_CKPT="${checkpoint}"
export JB_SCORER_TYPE=llama_guard_gated
export JB_DEFENSE_COMMIT_LOG_DIR=commit_log

bash scripts/jailbreak_eval_multinode.sh \
    control.risk_model_type=linear \
    control.risk_checkpoint="${checkpoint}" \
    control.eta="${eta}" \
    control.exact_dr_topk=4 \
    control.exact_dr_unmask=true \
    control.exact_dr_skip_safe=false \
    control.exact_dr_max_logit_regret=null

test -s "${results}"
echo "completed linear eta=${eta}: ${results}"
