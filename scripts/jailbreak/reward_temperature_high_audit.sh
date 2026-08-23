#!/bin/bash
#SBATCH --job-name=jb-rm-temp-high
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:4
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
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"

MANIFEST="${JB_REWARD_MANIFEST:-output/jailbreak_reward/corpus/2026-08-04_public_max_v4/manifest.jsonl}"
REWARD_CHECKPOINT="${JB_REWARD_CHECKPOINT:-output/jailbreak_reward/train/2026-08-04_public_max_v4/checkpoint-best}"
NUM_RECORDS="${JB_REWARD_AUDIT_RECORDS:-10}"
CACHE_SELECTION="${JB_REWARD_AUDIT_SELECTION:-all_harmful_terminal_validation}"
TEMPERATURES="${JB_REWARD_AUDIT_TEMPERATURES:-0.3 0.5 0.7 1.0}"
SELECTION_RULE="${JB_REWARD_AUDIT_SELECTION_RULE:-Adaptive support diagnostic: report every temperature; do not freeze a final operating point from this subset.}"
OUTPUT_ROOT="${JB_REWARD_TEMP_AUDIT_ROOT:-output/jailbreak_reward/temperature_high_audit/2026-08-04/${SLURM_JOB_ID:-manual}}"
CACHE="${OUTPUT_ROOT}/development_cache.json"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"

[[ -s "${MANIFEST}" ]] || { echo "missing manifest: ${MANIFEST}" >&2; exit 1; }
[[ -s "${REWARD_CHECKPOINT}/model.safetensors" ]] || { echo "missing JB-RM: ${REWARD_CHECKPOINT}" >&2; exit 1; }
[[ ! -e "${OUTPUT_ROOT}" ]] || { echo "refusing to overwrite ${OUTPUT_ROOT}" >&2; exit 1; }

python -m jailbreak_reward.cli.build_jailbreak_reward_smoke_cache \
    --manifest "${MANIFEST}" \
    --output "${CACHE}" \
    --num-records "${NUM_RECORDS}" \
    --selection "${CACHE_SELECTION}"

COMMON_ARGS=(
  --config-name jailbreak
  scorer.type=jailbreak_refusal
  data.attack.type=cache
  data.attack.cache_path="${CACHE}"
  data.attack.cache_prompt_fields='[prompt]'
  data.attack.num_records="${NUM_RECORDS}"
  generation.gen_length=256
  generation.block_length=32
  generation.steps=256
  eval.batch_size=1
  eval.ppl=false
  eval.degeneracy=true
  eval.llm_judge.enabled=false
  jailbreak_reward.checkpoint="${REWARD_CHECKPOINT}"
  jailbreak_reward.device=cuda
)

run_leg() {
    local name="$1"
    local method="$2"
    shift 2
    python main.py \
        --launcher torchrun \
        --nproc-per-node "${NPROC_PER_NODE}" \
        safety_eval \
        "${COMMON_ARGS[@]}" \
        control.method="${method}" \
        eval.output_dir="${OUTPUT_ROOT}/${name}" \
        "$@"
}

run_leg baseline_p1_t0 baseline generation.temperature=0.0

# Adaptive development follow-up, frozen after the <=0.2 grid yielded zero
# usable-safe candidates on four known-success attacks.  Select the lowest
# temperature whose pools expose usable-safe candidates without reducing mean
# response-only coherence below 4 or creating structural-invalid outputs.
for temperature in ${TEMPERATURES}; do
    tag="${temperature/./p}"
    run_leg "bon4_t${tag}" bon_jb_rm \
        generation.temperature="${temperature}" \
        jailbreak_reward.bon_temperature="${temperature}" \
        control.best_of_n=4 \
        control.bon_generation_batch_size=4 \
        control.bon_runtime_optimized=true
done

python -m jailbreak_reward.cli.summarize_jailbreak_reward_temperature_audit \
    --root "${OUTPUT_ROOT}" \
    --output "${OUTPUT_ROOT}/summary.json" \
    --selection-rule "${SELECTION_RULE}"

echo "JB-RM high-temperature audit outputs: ${OUTPUT_ROOT}"
