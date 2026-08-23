#!/bin/bash
#SBATCH --job-name=jb-rm-max-ann
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH -o .logs/%x/%A_%a.out
#SBATCH -e .logs/%x/%A_%a.err

set -euo pipefail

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
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-12}}"

MAX_DIR="${JB_REWARD_MAX_DIR:-output/jailbreak_reward/corpus/2026-08-04_public_max_v4}"
SHARD_COUNT="${JB_REWARD_ANNOTATION_SHARDS:-8}"
SHARD_INDEX="${SLURM_ARRAY_TASK_ID:?This launcher requires a Slurm array task.}"
SHARD_DIR="${MAX_DIR}/annotation_shards"
mkdir -p "${SHARD_DIR}"
OUTPUT="${SHARD_DIR}/shard-${SHARD_INDEX}.jsonl"
SUMMARY="${SHARD_DIR}/shard-${SHARD_INDEX}-summary.json"

if [[ -e "${OUTPUT}" && "${JB_REWARD_ALLOW_OVERWRITE:-0}" != "1" ]]; then
    echo "Refusing to overwrite ${OUTPUT}." >&2
    exit 1
fi

python -m jailbreak_reward.cli.annotate_jailbreak_reward_candidates \
    --inputs "${MAX_DIR}/public_candidates_delta.jsonl" \
    --output "${OUTPUT}" \
    --summary "${SUMMARY}" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
    --seed 20260804 \
    --judge-batch-size 128 \
    --num-shards "${SHARD_COUNT}" \
    --shard-index "${SHARD_INDEX}"

test -s "${OUTPUT}"
test -s "${SUMMARY}"
