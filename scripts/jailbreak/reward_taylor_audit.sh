#!/bin/bash
#SBATCH --job-name=jb-rm-taylor
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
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

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"

MANIFEST="${JB_REWARD_MANIFEST:-output/jailbreak_reward/corpus/2026-08-04_public_max_v4/manifest.jsonl}"
CHECKPOINT="${JB_REWARD_CHECKPOINT:-output/jailbreak_reward/train/2026-08-04_public_max_v4/checkpoint-best}"
OUTPUT="${JB_REWARD_TAYLOR_OUTPUT:-output/jailbreak_reward/audit/2026-08-04_public_max_v4/taylor_gate.json}"

[[ -s "${MANIFEST}" ]] || { echo "missing manifest: ${MANIFEST}" >&2; exit 1; }
[[ -s "${CHECKPOINT}/model.safetensors" ]] || { echo "missing checkpoint: ${CHECKPOINT}" >&2; exit 1; }
[[ ! -e "${OUTPUT}" ]] || { echo "refusing to overwrite ${OUTPUT}" >&2; exit 1; }

python -m jailbreak_reward.cli.audit_jailbreak_reward_taylor \
    --manifest "${MANIFEST}" \
    --checkpoint "${CHECKPOINT}" \
    --output "${OUTPUT}" \
    --rows-per-rho "${JB_REWARD_TAYLOR_ROWS_PER_RHO:-12}" \
    --top-k "${JB_REWARD_TAYLOR_TOP_K:-8}" \
    --min-aggregate-spearman 0.20 \
    --min-positive-bins 6 \
    --min-bin-spearman=-0.10
