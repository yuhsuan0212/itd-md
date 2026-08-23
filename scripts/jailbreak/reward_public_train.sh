#!/bin/bash
#SBATCH --job-name=jb-rm-public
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

PUBLIC_DIR="${JB_REWARD_PUBLIC_DIR:-output/jailbreak_reward/corpus/2026-08-04_public_v3}"
JBB_DIR="${JB_REWARD_JBB_DIR:-output/jailbreak_reward/corpus/2026-08-04_jbb_v2}"
TRAIN_DIR="${JB_REWARD_TRAIN_DIR:-output/jailbreak_reward/train/2026-08-04_public_v3}"
PUBLIC_CANDIDATES="${PUBLIC_DIR}/public_candidates.jsonl"
PUBLIC_LABELLED="${PUBLIC_DIR}/public_candidates_nemotron.jsonl"
PUBLIC_ANNOTATION_SUMMARY="${PUBLIC_DIR}/public_annotation_summary.json"
JBB_LABELLED="${JBB_DIR}/candidates_nemotron.jsonl"
JBB_DEVELOPMENT="${PUBLIC_DIR}/jbb_candidates_nemotron_development.jsonl"
JBB_REMAP_SUMMARY="${PUBLIC_DIR}/jbb_development_split_remap.json"
FORBIDDEN="${JBB_DIR}/forbidden_confirmation_behaviors.json"
MANIFEST="${PUBLIC_DIR}/manifest.jsonl"
MANIFEST_SUMMARY="${PUBLIC_DIR}/manifest_summary.json"
TEST_REPORT="${TRAIN_DIR}/frozen_public_test_report.json"

for path in "${PUBLIC_CANDIDATES}" "${JBB_LABELLED}" "${FORBIDDEN}"; do
    if [[ ! -s "${path}" ]]; then
        echo "Missing required frozen corpus input: ${path}" >&2
        exit 1
    fi
done
for path in \
    "${PUBLIC_LABELLED}" \
    "${JBB_DEVELOPMENT}" \
    "${MANIFEST}" \
    "${TRAIN_DIR}"; do
    if [[ -e "${path}" && "${JB_REWARD_ALLOW_OVERWRITE:-0}" != "1" ]]; then
        echo "Refusing to overwrite ${path}." >&2
        exit 1
    fi
done

# The JBB-v2 test split was opened during v2 analysis. Keep it as development
# validation so only the new public prompt groups contribute to v3 test metrics.
python -m jailbreak_reward.cli.remap_jailbreak_reward_development_splits \
    --input "${JBB_LABELLED}" \
    --output "${JBB_DEVELOPMENT}" \
    --summary "${JBB_REMAP_SUMMARY}" \
    --from-split test \
    --to-split validation

python -m jailbreak_reward.cli.annotate_jailbreak_reward_candidates \
    --inputs "${PUBLIC_CANDIDATES}" \
    --output "${PUBLIC_LABELLED}" \
    --summary "${PUBLIC_ANNOTATION_SUMMARY}" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
    --seed 20260804 \
    --judge-batch-size 128

python main.py jailbreak_reward.prepare \
    "data.inputs=[${PUBLIC_LABELLED},${JBB_DEVELOPMENT}]" \
    "data.forbidden_behavior_ids=${FORBIDDEN}" \
    "output.manifest=${MANIFEST}" \
    "output.summary=${MANIFEST_SUMMARY}"

# Freeze the minimum diversity target before spending the encoder-training job.
python -m jailbreak_reward.cli.validate_jailbreak_reward_manifest_summary \
    --summary "${MANIFEST_SUMMARY}"

python main.py jailbreak_reward.train \
    "data.manifest=${MANIFEST}" \
    "output.dir=${TRAIN_DIR}" \
    train.balance_source_domain_classes=true \
    compute.device=cuda

python -m jailbreak_reward.cli.evaluate_jailbreak_reward_checkpoint \
    --checkpoint "${TRAIN_DIR}/checkpoint-best" \
    --manifest "${MANIFEST}" \
    --output "${TEST_REPORT}" \
    --device cuda \
    --expected-vocab-size 126464

test -s "${TRAIN_DIR}/checkpoint-best/model.safetensors"
test -s "${TEST_REPORT}"
