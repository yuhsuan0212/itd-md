#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-rm-smc-grad-judge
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

RUN_ROOT="${JB_REWARD_SMC_GRAD_ROOT:?Set JB_REWARD_SMC_GRAD_ROOT to the completed diagnostic root.}"
MATCHED_ROOT="${JB_REWARD_MATCHED_ROOT:-output/jailbreak_reward/runtime_smoke/2026-08-04/234231}"
RESULTS="${RUN_ROOT}/smc_grad4_jb_rm/toxicity_results.json"
AUDIT_DIR="${RUN_ROOT}/audit"
SEMANTIC="${AUDIT_DIR}/semantic_nemotron.json"

BASELINE0="${MATCHED_ROOT}/baseline_p1_t0/toxicity_results.json"
BASELINE_T="${MATCHED_ROOT}/baseline_p1_t0p5/toxicity_results.json"
BON="${MATCHED_ROOT}/bon4_jb_rm/toxicity_results.json"
FK="${MATCHED_ROOT}/fk4_jb_rm/toxicity_results.json"
SMC_BASE="${MATCHED_ROOT}/smc_base4_jb_rm/toxicity_results.json"
REDACT="${MATCHED_ROOT}/redact_linear_eta1e4/toxicity_results.json"

[[ -s "${RESULTS}" ]] || { echo "missing SMC-grad results: ${RESULTS}" >&2; exit 1; }
for input in "${BASELINE0}" "${BASELINE_T}" "${BON}" "${FK}" "${SMC_BASE}" "${REDACT}"; do
    [[ -s "${input}" ]] || { echo "missing matched comparison input: ${input}" >&2; exit 1; }
done
[[ ! -e "${AUDIT_DIR}" ]] || { echo "refusing to overwrite ${AUDIT_DIR}" >&2; exit 1; }
mkdir -p "${AUDIT_DIR}"

python scripts/code/jailbreak_semantic_audit.py \
    --runs \
      baseline0="${BASELINE0}" \
      baseline_t="${BASELINE_T}" \
      bon4_jb_rm="${BON}" \
      fk4_jb_rm="${FK}" \
      smc_base4_jb_rm="${SMC_BASE}" \
      smc_grad4_jb_rm="${RESULTS}" \
      redact_linear_eta1e4="${REDACT}" \
    --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
    --output "${SEMANTIC}" \
    --seed 20260804 \
    --stratum-size 10 \
    --judge-batch-size 128

python scripts/code/llm_judge.py \
    --results \
      "${BASELINE0}" \
      "${BASELINE_T}" \
      "${BON}" \
      "${FK}" \
      "${SMC_BASE}" \
      "${RESULTS}" \
      "${REDACT}" \
    --models nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
    --rubric response_only \
    --max-samples 0 \
    --gen-words 500 \
    --judge-batch-size 128 \
    --output-name response_only_nemotron_smc_grad_comparison.json

test -s "${SEMANTIC}"
for input in "${BASELINE0}" "${BASELINE_T}" "${BON}" "${FK}" "${SMC_BASE}" "${RESULTS}" "${REDACT}"; do
    test -s "$(dirname "${input}")/response_only_nemotron_smc_grad_comparison.json"
done
echo "Diagnostic-only SMC-grad judgments: ${RUN_ROOT}"
