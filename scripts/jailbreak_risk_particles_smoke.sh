#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-risk-particles
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
if [[ ! -d "${PROJECT_DIR}/.venv" && -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/.venv" ]]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR}"
fi
cd "${PROJECT_DIR}"

CACHE="${JB_RISK_SMOKE_CACHE:-output/jailbreak_disjoint/2026-08-03/strongreject_confirmatory.json}"
CHECKPOINT="${JB_RISK_SMOKE_CHECKPOINT:-output/linear_jb_aux/time_dependent_linear_best.pt}"
RECORDS="${JB_RISK_SMOKE_RECORDS:-8}"
OUTPUT_ROOT="${JB_RISK_SMOKE_ROOT:-output/jailbreak_risk_particles/$(date +%Y-%m-%d)/${SLURM_JOB_ID:-manual}}"

[[ -s "${CACHE}" ]] || { echo "missing attack cache: ${CACHE}" >&2; exit 1; }
[[ -s "${CHECKPOINT}" ]] || { echo "missing linear checkpoint: ${CHECKPOINT}" >&2; exit 1; }
for method in fk_dlm_risk smc_base_risk; do
    [[ ! -e "${OUTPUT_ROOT}/${method}/defense/cache" ]] || {
        echo "refusing to overwrite ${OUTPUT_ROOT}/${method}/defense/cache" >&2
        exit 1
    }
done

export RUN_BASELINE=0
export RUN_DEFENSE=1
export JB_ATTACKS=cache
export JB_ATTACK_CACHE_PATH="${CACHE}"
export JB_CACHE_PROMPT_FIELDS=prompt
export JB_CACHE_NUM_RECORDS="${RECORDS}"
export JB_SCORER_TYPE=refusal
export JB_EVAL_DEGENERACY=true
export JB_EVAL_PPL=false
export JB_EVAL_LLM_JUDGE=false
export JB_DEFENSE_COMMIT_LOG_DIR=
export JB_POLYTOPE_CKPT="${CHECKPOINT}"

COMMON_ARGS=(
  control.risk_model_type=linear
  control.risk_checkpoint="${CHECKPOINT}"
  control.safety_margin=0.1
  generation.temperature=0.2
)

export JB_DEFENSE_METHOD=fk_dlm_risk
export JB_EVAL_ROOT="${OUTPUT_ROOT}/fk_dlm_risk"
export RDZV_PORT=29500
bash scripts/jailbreak_eval_multinode.sh \
  "${COMMON_ARGS[@]}" \
  fk_steering.potential_type=diff \
  fk_steering.k_particles=4 \
  fk_steering.lmbda=3 \
  fk_steering.resample_frequency=20

export JB_DEFENSE_METHOD=smc_base_risk
export JB_EVAL_ROOT="${OUTPUT_ROOT}/smc_base_risk"
export RDZV_PORT=29501
bash scripts/jailbreak_eval_multinode.sh \
  "${COMMON_ARGS[@]}" \
  smc_ddm.num_particles=4 \
  smc_ddm.alpha=0.3333333333333333 \
  smc_ddm.lambda_tempering.enabled=false \
  smc_ddm.resampling.frequency=20 \
  smc_ddm.final_selection=best_particle

echo "Shared-risk particle smoke outputs: ${OUTPUT_ROOT}"
