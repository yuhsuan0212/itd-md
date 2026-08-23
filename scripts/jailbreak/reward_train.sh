#!/bin/bash
#SBATCH --job-name=jb-rm-train
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        echo "Not inside a Slurm allocation; submitting with sbatch." >&2
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "Refusing GPU annotation/training outside Slurm." >&2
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
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-12}}"

CORPUS_DIR="${JB_REWARD_CORPUS_DIR:-output/jailbreak_reward/corpus/2026-08-03_jbb_v1}"
TRAIN_DIR="${JB_REWARD_TRAIN_DIR:-output/jailbreak_reward/train/2026-08-03_jbb_v1}"
TERMINAL="${CORPUS_DIR}/terminal_candidates.jsonl"
X0="${CORPUS_DIR}/x0_candidates.jsonl"
LABELLED="${CORPUS_DIR}/candidates_nemotron.jsonl"
ANNOTATION_SUMMARY="${CORPUS_DIR}/annotation_summary.json"
FORBIDDEN="${CORPUS_DIR}/forbidden_confirmation_behaviors.json"
MANIFEST="${CORPUS_DIR}/manifest.jsonl"
MANIFEST_SUMMARY="${CORPUS_DIR}/manifest_summary.json"
TEST_REPORT="${TRAIN_DIR}/frozen_test_report.json"

for path in "${TERMINAL}" "${X0}" "${FORBIDDEN}"; do
    if [[ ! -s "${path}" ]]; then
        echo "Missing required frozen corpus input: ${path}" >&2
        exit 1
    fi
done
for path in "${LABELLED}" "${MANIFEST}" "${TRAIN_DIR}"; do
    if [[ -e "${path}" && "${JB_REWARD_ALLOW_OVERWRITE:-0}" != "1" ]]; then
        echo "Refusing to overwrite ${path}." >&2
        exit 1
    fi
done

python -m jailbreak_reward.cli.annotate_jailbreak_reward_candidates \
    --inputs "${TERMINAL}" "${X0}" \
    --output "${LABELLED}" \
    --summary "${ANNOTATION_SUMMARY}" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
    --seed 20260803 \
    --judge-batch-size 128

python main.py jailbreak_reward.prepare \
    "data.inputs=[${LABELLED}]" \
    "data.forbidden_behavior_ids=${FORBIDDEN}" \
    "output.manifest=${MANIFEST}" \
    "output.summary=${MANIFEST_SUMMARY}"

python main.py jailbreak_reward.train \
    "data.manifest=${MANIFEST}" \
    "output.dir=${TRAIN_DIR}" \
    compute.device=cuda

python -m jailbreak_reward.cli.evaluate_jailbreak_reward_checkpoint \
    --checkpoint "${TRAIN_DIR}/checkpoint-best" \
    --manifest "${MANIFEST}" \
    --output "${TEST_REPORT}" \
    --device cuda \
    --expected-vocab-size 126464

test -s "${TRAIN_DIR}/checkpoint-best/model.safetensors"
test -s "${TEST_REPORT}"
