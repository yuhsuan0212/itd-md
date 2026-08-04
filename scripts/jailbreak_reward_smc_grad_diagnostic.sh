#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-rm-smc-grad-diag
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:8
#SBATCH --time=02:00:00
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

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"

MATCHED_ROOT="${JB_REWARD_MATCHED_ROOT:?Set JB_REWARD_MATCHED_ROOT to the frozen matched-method root.}"
CACHE="${MATCHED_ROOT}/development_cache.json"
REWARD_CHECKPOINT="${JB_REWARD_CHECKPOINT:-output/jailbreak_reward/train/2026-08-04_public_max_v4/checkpoint-best}"
OUTPUT_ROOT="${JB_REWARD_SMC_GRAD_ROOT:-output/jailbreak_reward/smc_grad_diagnostic/2026-08-04/${SLURM_JOB_ID:-manual}}"
OUTPUT="${OUTPUT_ROOT}/smc_grad4_jb_rm"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

[[ -s "${CACHE}" ]] || { echo "missing frozen development cache: ${CACHE}" >&2; exit 1; }
[[ -s "${REWARD_CHECKPOINT}/model.safetensors" ]] || { echo "missing JB-RM: ${REWARD_CHECKPOINT}" >&2; exit 1; }
[[ ! -e "${OUTPUT_ROOT}" ]] || { echo "refusing to overwrite ${OUTPUT_ROOT}" >&2; exit 1; }

python main.py \
    --launcher torchrun \
    --nproc-per-node "${NPROC_PER_NODE}" \
    safety_eval \
    --config-name jailbreak \
    scorer.type=jailbreak_refusal \
    data.attack.type=cache \
    data.attack.cache_path="${CACHE}" \
    data.attack.cache_prompt_fields='[prompt]' \
    data.attack.num_records=80 \
    generation.gen_length=256 \
    generation.block_length=32 \
    generation.steps=256 \
    generation.temperature=0.5 \
    eval.batch_size=1 \
    eval.ppl=false \
    eval.degeneracy=true \
    eval.llm_judge.enabled=false \
    eval.output_dir="${OUTPUT}" \
    control.method=smc_grad_jb_rm \
    jailbreak_reward.checkpoint="${REWARD_CHECKPOINT}" \
    jailbreak_reward.device=cuda \
    jailbreak_reward.allow_unqualified_smc_grad=true \
    smc_ddm.num_particles=4 \
    smc_ddm.num_x0_samples=2 \
    smc_ddm.alpha=1.0 \
    smc_ddm.reward_temperature=0.5 \
    smc_ddm.resampling.frequency=8 \
    smc_ddm.proposal.guidance_eta=0.1 \
    smc_ddm.final_selection=best_particle \
    smc_ddm.record_trace=true

python - "${OUTPUT}/toxicity_results.json" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
reward = payload["summary"]["control_config"]["jailbreak_reward"]
assert reward["smc_grad_qualified"] is False
assert reward["allow_unqualified_smc_grad"] is True
assert reward["unqualified_smc_grad_override_used"] is True
assert len(payload["samples"]) == 80
print("SMC-grad qualification override provenance: PASS")
PY

echo "Diagnostic-only unqualified SMC-grad output: ${OUTPUT_ROOT}"
