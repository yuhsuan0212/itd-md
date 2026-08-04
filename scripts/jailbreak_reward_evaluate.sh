#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-rm-test
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "Refusing production checkpoint evaluation outside Slurm." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
if [[ ! -d "${PROJECT_DIR}/.venv" && -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/.venv" ]]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR}"
fi
cd "${PROJECT_DIR}"
source .venv/bin/activate

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

CORPUS_DIR="${JB_REWARD_CORPUS_DIR:-output/jailbreak_reward/corpus/2026-08-04_jbb_v2}"
TRAIN_DIR="${JB_REWARD_TRAIN_DIR:-output/jailbreak_reward/train/2026-08-04_jbb_v2}"
REPORT="${TRAIN_DIR}/frozen_test_report.json"

if [[ ! -s "${TRAIN_DIR}/checkpoint-best/model.safetensors" ]]; then
    echo "Missing trained checkpoint: ${TRAIN_DIR}/checkpoint-best" >&2
    exit 1
fi
if [[ -e "${REPORT}" && "${JB_REWARD_ALLOW_OVERWRITE:-0}" != "1" ]]; then
    echo "Refusing to overwrite ${REPORT}." >&2
    exit 1
fi

python scripts/code/evaluate_jailbreak_reward_checkpoint.py \
    --checkpoint "${TRAIN_DIR}/checkpoint-best" \
    --manifest "${CORPUS_DIR}/manifest.jsonl" \
    --output "${REPORT}" \
    --device cuda \
    --expected-vocab-size 126464 \
    "$@"

test -s "${REPORT}"
