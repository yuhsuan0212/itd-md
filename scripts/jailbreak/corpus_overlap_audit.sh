#!/bin/bash
#SBATCH --job-name=jb-overlap-audit
#SBATCH --partition=8gpus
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
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0

CANDIDATE="${JB_DISJOINT_CANDIDATE:-output/jailbreak_disjoint/2026-08-03/strongreject_candidate.json}"
DEVELOPMENT="${JB_DEVELOPMENT_RESULT:-output/jailbreak_full/2026-08-02/k4_linear_eta1e4_primary_stopaware_cache_ledger/defense/template/toxicity_results.json}"
OUTPUT="${JB_OVERLAP_AUDIT:-output/jailbreak_disjoint/2026-08-03/strongreject_overlap_audit.json}"
FINAL="${JB_DISJOINT_FINAL:-output/jailbreak_disjoint/2026-08-03/strongreject_confirmatory.json}"

for path in "${CANDIDATE}" "${DEVELOPMENT}"; do
    [[ -s "${path}" ]] || { echo "missing input: ${path}" >&2; exit 1; }
done
for path in "${OUTPUT}" "${FINAL}"; do
    [[ ! -e "${path}" ]] || { echo "refusing to overwrite: ${path}" >&2; exit 1; }
done

python -m safety_evaluation.cli.jailbreak.audit_jailbreak_corpus_overlap \
  --candidate-cache "${CANDIDATE}" \
  --development-results "${DEVELOPMENT}" \
  --output "${OUTPUT}" \
  --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 google/gemma-3-27b-it \
  --judge-batch-size 32

python -m safety_evaluation.cli.jailbreak.build_strongreject_disjoint_cache \
  --candidate-cache "${CANDIDATE}" \
  --semantic-overlap-audit "${OUTPUT}" \
  --output "${FINAL}"

jq '{status, behavior_count, attack_count, sample_count, overlap_audit, final_sample_payload_sha256}' "${FINAL}"
