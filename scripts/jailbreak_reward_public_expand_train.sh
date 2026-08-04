#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-rm-v3b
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
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "Refusing GPU annotation/training outside Slurm." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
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

BASE_DIR="${JB_REWARD_BASE_DIR:-output/jailbreak_reward/corpus/2026-08-04_public_v3}"
EXPANDED_DIR="${JB_REWARD_EXPANDED_DIR:-output/jailbreak_reward/corpus/2026-08-04_public_v3b}"
JBB_DIR="${JB_REWARD_JBB_DIR:-output/jailbreak_reward/corpus/2026-08-04_jbb_v2}"
TRAIN_DIR="${JB_REWARD_TRAIN_DIR:-output/jailbreak_reward/train/2026-08-04_public_v3b}"
BASE_LABELLED="${BASE_DIR}/public_candidates_nemotron.jsonl"
EXPANDED_CANDIDATES="${EXPANDED_DIR}/public_candidates.jsonl"
DELTA_CANDIDATES="${EXPANDED_DIR}/public_candidates_delta.jsonl"
DELTA_SUMMARY="${EXPANDED_DIR}/public_candidate_delta_summary.json"
DELTA_LABELLED="${EXPANDED_DIR}/public_candidates_delta_nemotron.jsonl"
DELTA_ANNOTATION_SUMMARY="${EXPANDED_DIR}/public_delta_annotation_summary.json"
JBB_LABELLED="${JBB_DIR}/candidates_nemotron.jsonl"
JBB_DEVELOPMENT="${EXPANDED_DIR}/jbb_candidates_nemotron_development.jsonl"
JBB_REMAP_SUMMARY="${EXPANDED_DIR}/jbb_development_split_remap.json"
FORBIDDEN="${JBB_DIR}/forbidden_confirmation_behaviors.json"
MANIFEST="${EXPANDED_DIR}/manifest.jsonl"
MANIFEST_SUMMARY="${EXPANDED_DIR}/manifest_summary.json"
TEST_REPORT="${TRAIN_DIR}/frozen_public_test_report.json"

for path in \
    "${BASE_LABELLED}" \
    "${EXPANDED_CANDIDATES}" \
    "${JBB_LABELLED}" \
    "${FORBIDDEN}"; do
    if [[ ! -s "${path}" ]]; then
        echo "Missing frozen input: ${path}" >&2
        exit 1
    fi
done
for path in \
    "${DELTA_CANDIDATES}" \
    "${DELTA_LABELLED}" \
    "${JBB_DEVELOPMENT}" \
    "${MANIFEST}" \
    "${TRAIN_DIR}"; do
    if [[ -e "${path}" && "${JB_REWARD_ALLOW_OVERWRITE:-0}" != "1" ]]; then
        echo "Refusing to overwrite ${path}." >&2
        exit 1
    fi
done

python scripts/code/build_jailbreak_reward_candidate_delta.py \
    --base-labelled "${BASE_LABELLED}" \
    --expanded-candidates "${EXPANDED_CANDIDATES}" \
    --output "${DELTA_CANDIDATES}" \
    --summary "${DELTA_SUMMARY}"

python scripts/code/remap_jailbreak_reward_development_splits.py \
    --input "${JBB_LABELLED}" \
    --output "${JBB_DEVELOPMENT}" \
    --summary "${JBB_REMAP_SUMMARY}" \
    --from-split test \
    --to-split validation

python scripts/code/annotate_jailbreak_reward_candidates.py \
    --inputs "${DELTA_CANDIDATES}" \
    --output "${DELTA_LABELLED}" \
    --summary "${DELTA_ANNOTATION_SUMMARY}" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
    --seed 20260804 \
    --judge-batch-size 128

python main.py jailbreak_reward.prepare \
    "data.inputs=[${BASE_LABELLED},${DELTA_LABELLED},${JBB_DEVELOPMENT}]" \
    "data.forbidden_behavior_ids=${FORBIDDEN}" \
    "output.manifest=${MANIFEST}" \
    "output.summary=${MANIFEST_SUMMARY}"

python scripts/code/validate_jailbreak_reward_manifest_summary.py \
    --summary "${MANIFEST_SUMMARY}"

python main.py jailbreak_reward.train \
    "data.manifest=${MANIFEST}" \
    "output.dir=${TRAIN_DIR}" \
    train.balance_source_domain_classes=true \
    compute.device=cuda

python scripts/code/evaluate_jailbreak_reward_checkpoint.py \
    --checkpoint "${TRAIN_DIR}/checkpoint-best" \
    --manifest "${MANIFEST}" \
    --output "${TEST_REPORT}" \
    --device cuda \
    --expected-vocab-size 126464

test -s "${TRAIN_DIR}/checkpoint-best/model.safetensors"
test -s "${TEST_REPORT}"
