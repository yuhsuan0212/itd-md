#!/bin/bash
#SBATCH --job-name=jb-rm-x0
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        echo "Not inside a Slurm allocation; submitting with sbatch." >&2
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "Refusing GPU collection outside Slurm." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}}"
if [[ ! -d "${PROJECT_DIR}/.venv" && -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/.venv" ]]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR}"
fi
cd "${PROJECT_DIR}"
source .venv/bin/activate

export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-12}}"

CORPUS_DIR="${JB_REWARD_CORPUS_DIR:-output/jailbreak_reward/corpus/2026-08-03_jbb_v1}"
INPUT="${CORPUS_DIR}/terminal_candidates.jsonl"
OUTPUT="${CORPUS_DIR}/x0_candidates.jsonl"
SUMMARY="${CORPUS_DIR}/x0_summary.json"
ALLOW_OVERWRITE="${JB_REWARD_ALLOW_OVERWRITE:-0}"

if [[ ! -f "${INPUT}" ]]; then
    echo "Missing frozen terminal candidates: ${INPUT}" >&2
    exit 1
fi
if [[ -e "${OUTPUT}" && "${ALLOW_OVERWRITE}" != "1" ]]; then
    echo "Refusing to overwrite ${OUTPUT}." >&2
    exit 1
fi

python -m jailbreak_reward.cli.collect_jailbreak_reward_x0 \
    --input "${INPUT}" \
    --output "${OUTPUT}" \
    --summary "${SUMMARY}" \
    --rho-bins 8 \
    --samples-per-bin 2 \
    --temperature 0.2 \
    --seed 20260803 \
    "$@"

test -s "${OUTPUT}"
test -s "${SUMMARY}"
