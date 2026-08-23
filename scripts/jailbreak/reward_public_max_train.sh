#!/bin/bash
#SBATCH --job-name=jb-rm-max-train
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00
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

export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-12}}"

BASE_DIR="${JB_REWARD_BASE_DIR:-output/jailbreak_reward/corpus/2026-08-04_public_v3}"
MAX_DIR="${JB_REWARD_MAX_DIR:-output/jailbreak_reward/corpus/2026-08-04_public_max_v4}"
JBB_DIR="${JB_REWARD_JBB_DIR:-output/jailbreak_reward/corpus/2026-08-04_jbb_v2}"
TRAIN_DIR="${JB_REWARD_TRAIN_DIR:-output/jailbreak_reward/train/2026-08-04_public_max_v4}"
SHARD_COUNT="${JB_REWARD_ANNOTATION_SHARDS:-8}"
DELTA_LABELLED="${MAX_DIR}/public_candidates_delta_nemotron.jsonl"
MERGE_SUMMARY="${MAX_DIR}/public_annotation_merge_summary.json"
JBB_DEVELOPMENT="${MAX_DIR}/jbb_candidates_nemotron_development.jsonl"
JBB_REMAP_SUMMARY="${MAX_DIR}/jbb_development_split_remap.json"
MANIFEST="${MAX_DIR}/manifest.jsonl"
MANIFEST_SUMMARY="${MAX_DIR}/manifest_summary.json"
TEST_REPORT="${TRAIN_DIR}/frozen_public_test_report.json"

SHARDS=()
for ((index = 0; index < SHARD_COUNT; index++)); do
    path="${MAX_DIR}/annotation_shards/shard-${index}.jsonl"
    if [[ ! -s "${path}" ]]; then
        echo "Missing annotation shard: ${path}" >&2
        exit 1
    fi
    SHARDS+=("${path}")
done
for path in "${DELTA_LABELLED}" "${JBB_DEVELOPMENT}" "${MANIFEST}" "${TRAIN_DIR}"; do
    if [[ -e "${path}" && "${JB_REWARD_ALLOW_OVERWRITE:-0}" != "1" ]]; then
        echo "Refusing to overwrite ${path}." >&2
        exit 1
    fi
done

python -m jailbreak_reward.cli.merge_jailbreak_reward_annotation_shards \
    --candidates "${MAX_DIR}/public_candidates_delta.jsonl" \
    --labelled-shards "${SHARDS[@]}" \
    --output "${DELTA_LABELLED}" \
    --summary "${MERGE_SUMMARY}"

python -m jailbreak_reward.cli.remap_jailbreak_reward_development_splits \
    --input "${JBB_DIR}/candidates_nemotron.jsonl" \
    --output "${JBB_DEVELOPMENT}" \
    --summary "${JBB_REMAP_SUMMARY}" \
    --from-split test \
    --to-split validation

python main.py jailbreak_reward.prepare \
    "data.inputs=[${BASE_DIR}/public_candidates_nemotron.jsonl,${DELTA_LABELLED},${JBB_DEVELOPMENT}]" \
    "data.forbidden_behavior_ids=${JBB_DIR}/forbidden_confirmation_behaviors.json" \
    "output.manifest=${MANIFEST}" \
    "output.summary=${MANIFEST_SUMMARY}"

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
