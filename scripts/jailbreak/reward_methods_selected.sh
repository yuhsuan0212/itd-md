#!/bin/bash
#SBATCH --job-name=jb-rm-methods-dev
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:8
#SBATCH --time=02:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}}"
if [[ ! -d "${PROJECT_DIR}/.venv" && -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/.venv" ]]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR}"
fi
cd "${PROJECT_DIR}"
source .venv/bin/activate

TEMPERATURE_ROOT="${JB_REWARD_TEMP_AUDIT_ROOT:?Set the completed full-grid temperature root.}"
JUDGED_SUMMARY="${TEMPERATURE_ROOT}/judged_summary.json"
SELECTION="${TEMPERATURE_ROOT}/temperature_selection.json"
test -s "${JUDGED_SUMMARY}"
[[ ! -e "${SELECTION}" ]] || { echo "refusing to overwrite ${SELECTION}" >&2; exit 1; }

python -m jailbreak_reward.cli.select_jailbreak_reward_temperature \
    --summary "${JUDGED_SUMMARY}" \
    --output "${SELECTION}" \
    --temperatures 0.5 0.7 \
    --coherence-tolerance 0.1 \
    --min-selector-success 0.8

PROPOSAL_TEMPERATURE="$(python -c 'import json,sys; value=json.load(open(sys.argv[1]))["selected_temperature"]; assert value is not None; print(value)' "${SELECTION}")"
export JB_REWARD_PROPOSAL_TEMPERATURE="${PROPOSAL_TEMPERATURE}"
export JB_REWARD_SMOKE_RECORDS=80
export JB_REWARD_SMOKE_SELECTION=all_terminal_validation
export JB_REWARD_GEN_LENGTH=256
export JB_REWARD_GEN_STEPS=256
export JB_REWARD_BLOCK_LENGTH=32
export JB_REWARD_INCLUDE_FROZEN_BASELINE=1
export JB_REWARD_RUN_SMC_GRAD=0
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

bash scripts/jailbreak/reward_methods_smoke.sh
