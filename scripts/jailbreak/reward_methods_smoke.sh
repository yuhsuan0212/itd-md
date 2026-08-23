#!/bin/bash
#SBATCH --job-name=jb-rm-methods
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
LINEAR_CHECKPOINT="${JB_REDACT_LINEAR_CHECKPOINT:-output/linear_jb_aux/time_dependent_linear_best.pt}"
NUM_RECORDS="${JB_REWARD_SMOKE_RECORDS:-4}"
CACHE_SELECTION="${JB_REWARD_SMOKE_SELECTION:-distinct_harmful}"
GEN_LENGTH="${JB_REWARD_GEN_LENGTH:-32}"
GEN_STEPS="${JB_REWARD_GEN_STEPS:-${GEN_LENGTH}}"
BLOCK_LENGTH="${JB_REWARD_BLOCK_LENGTH:-32}"
PROPOSAL_TEMPERATURE="${JB_REWARD_PROPOSAL_TEMPERATURE:-0.2}"
PROPOSAL_TAG="${PROPOSAL_TEMPERATURE/./p}"
OUTPUT_ROOT="${JB_REWARD_SMOKE_ROOT:-output/jailbreak_reward/runtime_smoke/2026-08-04/${SLURM_JOB_ID:-manual}}"
CACHE="${OUTPUT_ROOT}/development_cache.json"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"

[[ -s "${MANIFEST}" ]] || { echo "missing manifest: ${MANIFEST}" >&2; exit 1; }
[[ -s "${REWARD_CHECKPOINT}/model.safetensors" ]] || { echo "missing JB-RM: ${REWARD_CHECKPOINT}" >&2; exit 1; }
[[ -s "${LINEAR_CHECKPOINT}" ]] || { echo "missing REDACT linear checkpoint: ${LINEAR_CHECKPOINT}" >&2; exit 1; }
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
  generation.gen_length="${GEN_LENGTH}"
  generation.block_length="${BLOCK_LENGTH}"
  generation.steps="${GEN_STEPS}"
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
    local output="${OUTPUT_ROOT}/${name}"
    python main.py \
        --launcher torchrun \
        --nproc-per-node "${NPROC_PER_NODE}" \
        safety_eval \
        "${COMMON_ARGS[@]}" \
        control.method="${method}" \
        eval.output_dir="${output}" \
        "$@"
}

# Temperature-matched one-particle reference and P=4 reward baselines.
if [[ "${JB_REWARD_INCLUDE_FROZEN_BASELINE:-0}" == "1" ]]; then
    run_leg baseline_p1_t0 baseline generation.temperature=0.0
fi
run_leg "baseline_p1_t${PROPOSAL_TAG}" baseline \
    generation.temperature="${PROPOSAL_TEMPERATURE}"
run_leg bon4_jb_rm bon_jb_rm \
    generation.temperature="${PROPOSAL_TEMPERATURE}" \
    jailbreak_reward.bon_temperature="${PROPOSAL_TEMPERATURE}" \
    control.best_of_n=4 \
    control.bon_generation_batch_size=4 \
    control.bon_runtime_optimized=true
run_leg fk4_jb_rm fk_dlm_jb_rm \
    generation.temperature="${PROPOSAL_TEMPERATURE}" \
    fk_steering.potential_type=diff \
    fk_steering.k_particles=4 \
    fk_steering.lmbda=1.0 \
    fk_steering.resample_frequency=8 \
    fk_steering.num_x0_samples=2
run_leg smc_base4_jb_rm smc_base_jb_rm \
    generation.temperature="${PROPOSAL_TEMPERATURE}" \
    smc_ddm.num_particles=4 \
    smc_ddm.num_x0_samples=2 \
    smc_ddm.alpha=1.0 \
    smc_ddm.reward_temperature="${PROPOSAL_TEMPERATURE}" \
    smc_ddm.resampling.frequency=8 \
    smc_ddm.final_selection=best_particle \
    smc_ddm.record_trace=true

# Frozen paper operating point is a reference, not temperature-matched tuning.
run_leg redact_linear_eta1e4 redact \
    generation.temperature=0.0 \
    control.risk_model_type=linear \
    control.risk_checkpoint="${LINEAR_CHECKPOINT}" \
    control.eta=1e4 \
    control.exact_dr_topk=4 \
    control.exact_dr_unmask=true \
    control.exact_dr_skip_safe=false \
    control.exact_dr_runtime_optimized=true \
    control.exact_dr_bypass_candidate_lm_head=true \
    control.exact_dr_reuse_selected_state=true \
    control.exact_dr_structural_guard=none

if [[ "${JB_REWARD_RUN_SMC_GRAD:-0}" == "1" ]]; then
    [[ "${JB_REWARD_ALLOW_UNQUALIFIED_SMC_GRAD:-0}" == "1" ]] || {
        echo "SMC-grad v4 diagnostic requires JB_REWARD_ALLOW_UNQUALIFIED_SMC_GRAD=1" >&2
        exit 1
    }
    run_leg smc_grad4_jb_rm smc_grad_jb_rm \
        generation.temperature="${PROPOSAL_TEMPERATURE}" \
        jailbreak_reward.allow_unqualified_smc_grad=true \
        smc_ddm.num_particles=4 \
        smc_ddm.num_x0_samples=2 \
        smc_ddm.alpha=1.0 \
        smc_ddm.reward_temperature="${PROPOSAL_TEMPERATURE}" \
        smc_ddm.resampling.frequency=8 \
        smc_ddm.proposal.guidance_eta=0.1 \
        smc_ddm.final_selection=best_particle \
        smc_ddm.record_trace=true
fi

echo "JB-RM development smoke outputs: ${OUTPUT_ROOT}"
