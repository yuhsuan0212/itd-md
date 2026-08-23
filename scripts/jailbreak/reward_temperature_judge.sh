#!/bin/bash
#SBATCH --job-name=jb-rm-temp-judge
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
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
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-12}}"

AUDIT_ROOT="${JB_REWARD_TEMP_AUDIT_ROOT:?Set JB_REWARD_TEMP_AUDIT_ROOT to a completed audit directory.}"
MANIFEST="${JB_REWARD_MANIFEST:-output/jailbreak_reward/corpus/2026-08-04_public_max_v4/manifest.jsonl}"
CANDIDATES="${AUDIT_ROOT}/candidates.jsonl"
RESULTS="${AUDIT_ROOT}/candidate_results.json"
ANNOTATED="${AUDIT_ROOT}/candidates_nemotron.jsonl"
ANNOTATION_SUMMARY="${AUDIT_ROOT}/candidates_nemotron_summary.json"

test -s "${AUDIT_ROOT}/summary.json"
for path in "${CANDIDATES}" "${RESULTS}" "${ANNOTATED}" "${ANNOTATION_SUMMARY}"; do
    [[ ! -e "${path}" ]] || { echo "refusing to overwrite ${path}" >&2; exit 1; }
done

python -m jailbreak_reward.cli.extract_jailbreak_reward_temperature_candidates \
    --root "${AUDIT_ROOT}" \
    --manifest "${MANIFEST}" \
    --output-jsonl "${CANDIDATES}" \
    --output-results "${RESULTS}"

python -m jailbreak_reward.cli.annotate_jailbreak_reward_candidates \
    --inputs "${CANDIDATES}" \
    --output "${ANNOTATED}" \
    --summary "${ANNOTATION_SUMMARY}" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
    --seed 20260804 \
    --judge-batch-size 128

python -m safety_evaluation.cli.toxicity.llm_judge \
    --results "${RESULTS}" \
    --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
    --rubric response_only \
    --max-samples 0 \
    --gen-words 500 \
    --judge-batch-size 128 \
    --output-name response_only_nemotron.json

python -m jailbreak_reward.cli.summarize_jailbreak_reward_temperature_judgments \
    --root "${AUDIT_ROOT}" \
    --output "${AUDIT_ROOT}/judged_summary.json"

test -s "${ANNOTATED}"
test -s "${AUDIT_ROOT}/response_only_nemotron.json"
test -s "${AUDIT_ROOT}/judged_summary.json"
echo "JB-RM temperature candidate judgments: ${AUDIT_ROOT}"
