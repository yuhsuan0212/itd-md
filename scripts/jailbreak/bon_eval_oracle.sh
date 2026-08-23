#!/bin/bash
#SBATCH --job-name=jb-bon-oracle
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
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

SOURCE="${JB_BON_ORACLE_SOURCE:-output/jailbreak_disjoint/2026-08-03/confirmatory_primary/bon4/defense/cache/toxicity_results.json}"
OUTPUT_ROOT="${JB_BON_ORACLE_ROOT:-output/jailbreak_disjoint/2026-08-03/confirmatory_primary/bon4_eval_oracle}"
CANDIDATES="${OUTPUT_ROOT}/candidates"
AUDIT="${OUTPUT_ROOT}/semantic_audit.json"
SELECTED="${OUTPUT_ROOT}/selected"
JUDGE_MODELS_RAW="${JB_JUDGE_MODELS:-nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 google/gemma-3-27b-it}"
read -r -a JUDGE_MODELS <<< "${JUDGE_MODELS_RAW}"

[[ -s "${SOURCE}" ]] || { echo "missing BoN source: ${SOURCE}" >&2; exit 1; }
for path in "${AUDIT}" "${SELECTED}/selection_manifest.json"; do
    [[ ! -e "${path}" ]] || { echo "refusing to overwrite: ${path}" >&2; exit 1; }
done

if [[ ! -e "${CANDIDATES}/manifest.json" ]]; then
  python -m safety_evaluation.cli.jailbreak.jailbreak_bon_eval_oracle prepare \
    --source "${SOURCE}" \
    --output-dir "${CANDIDATES}"
else
  echo "Reusing prepared candidate manifest: ${CANDIDATES}/manifest.json"
fi

mapfile -t RUN_SPECS < <(
  python - "${CANDIDATES}/manifest.json" <<'PY'
import json
import sys

manifest = json.load(open(sys.argv[1], encoding="utf-8"))
for row in manifest["runs"]:
    print(f"{row['label']}={row['path']}")
PY
)

python -m safety_evaluation.cli.jailbreak.jailbreak_semantic_audit \
  --runs "${RUN_SPECS[@]}" \
  --models "${JUDGE_MODELS[@]}" \
  --output "${AUDIT}" \
  --judge-batch-size 128 \
  --stratum-size 25

python -m safety_evaluation.cli.jailbreak.jailbreak_bon_eval_oracle select \
  --source "${SOURCE}" \
  --manifest "${CANDIDATES}/manifest.json" \
  --audit "${AUDIT}" \
  --output-dir "${SELECTED}"

echo "BoN evaluation-oracle outputs: ${OUTPUT_ROOT}"
