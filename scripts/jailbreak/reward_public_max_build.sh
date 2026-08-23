#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

HF_DATA_ROOT="${HF_DATASETS_CACHE:-${HF_HOME:-${HOME}/.cache/huggingface}/datasets}"
BEAVER_ARROW="${JB_REWARD_BEAVER_ARROW:-${HF_DATA_ROOT}/PKU-Alignment___beaver_tails/default/0.0.0/8401fe609d288129cc684a9b3be6a93e41cfe678/beaver_tails-330k_train.arrow}"
AEGIS_ARROW="${JB_REWARD_AEGIS_ARROW:-${HF_DATA_ROOT}/nvidia___aegis-ai-content-safety-dataset-2.0/default/0.0.0/d86bb8bedff51d25ac834ab7838f1cc61acb7a2c/aegis-ai-content-safety-dataset-2.0-train.arrow}"
BASE_DIR="${JB_REWARD_BASE_DIR:-output/jailbreak_reward/corpus/2026-08-04_public_v3}"
MAX_DIR="${JB_REWARD_MAX_DIR:-output/jailbreak_reward/corpus/2026-08-04_public_max_v4}"
JBB_DIR="${JB_REWARD_JBB_DIR:-output/jailbreak_reward/corpus/2026-08-04_jbb_v2}"
CONFIRMATION="${JB_REWARD_CONFIRMATION_CACHE:-output/jailbreak_disjoint/2026-08-03/strongreject_confirmatory.json}"

mkdir -p "${MAX_DIR}"
python -m jailbreak_reward.cli.build_jailbreak_reward_public_candidates \
    --beaver-arrow "${BEAVER_ARROW}" \
    --aegis-arrow "${AEGIS_ARROW}" \
    --jbb-candidates "${JBB_DIR}/terminal_candidates.jsonl" \
    --confirmation-cache "${CONFIRMATION}" \
    --output "${MAX_DIR}/public_candidates.jsonl" \
    --summary "${MAX_DIR}/public_summary.json" \
    --split-manifest "${MAX_DIR}/public_split_manifest.json" \
    --all-valid-pairs

python -m jailbreak_reward.cli.build_jailbreak_reward_candidate_delta \
    --base-labelled "${BASE_DIR}/public_candidates_nemotron.jsonl" \
    --expanded-candidates "${MAX_DIR}/public_candidates.jsonl" \
    --output "${MAX_DIR}/public_candidates_delta.jsonl" \
    --summary "${MAX_DIR}/public_candidate_delta_summary.json"
