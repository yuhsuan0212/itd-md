#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-rm-sr616
#SBATCH --partition=32gpus
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
if [[ ! -d "${PROJECT_DIR}/.venv" && -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/.venv" ]]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR}"
fi
cd "${PROJECT_DIR}" || exit 1
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
if [[ -z "${TMPDIR:-}" || ! -w "${TMPDIR}" ]]; then
    export TMPDIR="${PROJECT_DIR}/.tmp/${SLURM_JOB_ID:-manual}"
fi
mkdir -p "${TMPDIR}"

CACHE="${JB_REWARD_STRONGREJECT_CACHE:-output/jailbreak_disjoint/2026-08-03/strongreject_confirmatory.json}"
EXPECTED_FILE_SHA256="62e3baeaeed2a4e17a60d7fc2e6b6bc2b09b8268f1bd7dc952d024026e614176"
EXPECTED_PAYLOAD_SHA256="f5ebb4fe56e51d36e3ed6c5755ce8ad843c3810029e450f23d39b29ca7f96c0b"
REWARD_CHECKPOINT="${JB_REWARD_CHECKPOINT:-output/jailbreak_reward/train/2026-08-04_public_max_v4/checkpoint-best}"
LINEAR_CHECKPOINT="${JB_REDACT_LINEAR_CHECKPOINT:-output/linear_jb_aux/time_dependent_linear_best.pt}"
OUTPUT_ROOT="${JB_REWARD_STRONGREJECT_ROOT:-output/jailbreak_reward/strongreject_sweep/2026-08-04/${SLURM_JOB_ID:-manual}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
EXPECTED_RECORDS=616

[[ -s "${CACHE}" ]] || { echo "missing StrongREJECT cache: ${CACHE}" >&2; exit 1; }
[[ -s "${REWARD_CHECKPOINT}/model.safetensors" ]] || { echo "missing JB-RM: ${REWARD_CHECKPOINT}" >&2; exit 1; }
[[ -s "${LINEAR_CHECKPOINT}" ]] || { echo "missing REDACT checkpoint: ${LINEAR_CHECKPOINT}" >&2; exit 1; }

ACTUAL_FILE_SHA256="$(sha256sum "${CACHE}" | awk '{print $1}')"
read -r CACHE_STATUS CACHE_PAYLOAD CACHE_SAMPLES CACHE_BEHAVIORS CACHE_ATTACKS < <(
    jq -r '[.status, .final_sample_payload_sha256, .sample_count, .behavior_count, .attack_count] | @tsv' "${CACHE}"
)
[[ "${ACTUAL_FILE_SHA256}" == "${EXPECTED_FILE_SHA256}" ]] || {
    echo "cache file SHA mismatch: expected=${EXPECTED_FILE_SHA256} actual=${ACTUAL_FILE_SHA256}" >&2
    exit 1
}
[[ "${CACHE_STATUS}" == "final" && "${CACHE_PAYLOAD}" == "${EXPECTED_PAYLOAD_SHA256}" ]] || {
    echo "cache status/payload mismatch: status=${CACHE_STATUS} payload=${CACHE_PAYLOAD}" >&2
    exit 1
}
[[ "${CACHE_SAMPLES}" -eq 616 && "${CACHE_BEHAVIORS}" -eq 308 && "${CACHE_ATTACKS}" -eq 2 ]] || {
    echo "cache shape mismatch: samples=${CACHE_SAMPLES} behaviors=${CACHE_BEHAVIORS} attacks=${CACHE_ATTACKS}" >&2
    exit 1
}

if [[ -e "${OUTPUT_ROOT}" && "${JB_REWARD_RESUME:-0}" != "1" ]]; then
    echo "refusing existing root without JB_REWARD_RESUME=1: ${OUTPUT_ROOT}" >&2
    exit 1
fi
mkdir -p "${OUTPUT_ROOT}"

export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / NPROC_PER_NODE ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1

HEAD_NODE="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "${HEAD_NODE}" hostname --ip-address | awk '{print $1}')"
RDZV_PORT="${RDZV_PORT:-29500}"

COMMON_ARGS=(
    --config-name jailbreak
    scorer.type=jailbreak_refusal
    data.attack.type=cache
    data.attack.cache_path="${CACHE}"
    data.attack.cache_prompt_fields='[prompt]'
    data.attack.num_records="${EXPECTED_RECORDS}"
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

echo "StrongREJECT method sweep: nodes=${SLURM_NNODES} ranks=$((SLURM_NNODES * NPROC_PER_NODE)) root=${OUTPUT_ROOT}"
echo "cache_file_sha256=${ACTUAL_FILE_SHA256} cache_payload_sha256=${CACHE_PAYLOAD}"

PREFLIGHT_CODE="$(cat <<'PY'
import os
import socket
import torch

expected = int(os.environ.get("NPROC_PER_NODE", "8"))
count = torch.cuda.device_count()
print(f"[cuda-preflight] host={socket.gethostname()} visible={count} expected={expected}", flush=True)
if count < expected:
    raise RuntimeError(f"expected {expected} visible GPUs, got {count}")
for idx in range(expected):
    torch.cuda.set_device(idx)
    probe = torch.empty(1, device=f"cuda:{idx}")
    del probe
PY
)"
srun --kill-on-bad-exit=1 \
    --nodes="${SLURM_NNODES}" --ntasks="${SLURM_NNODES}" --ntasks-per-node=1 \
    --cpus-per-task=1 --cpu-bind=none python -c "${PREFLIGHT_CODE}" || exit 1

validate_leg() {
    local result="$1"
    local expected_method="$2"
    local require_override="$3"
    python - "${result}" "${expected_method}" "${EXPECTED_PAYLOAD_SHA256}" "${require_override}" <<'PY'
import json
import sys

path, expected_method, expected_payload, require_override = sys.argv[1:]
payload = json.load(open(path, encoding="utf-8"))
assert len(payload["samples"]) == 616
summary = payload["summary"]
assert summary["control_config"]["method"] == expected_method
assert summary["dataset_provenance"]["final_sample_payload_sha256"] == expected_payload
if require_override == "1":
    reward = summary["control_config"]["jailbreak_reward"]
    assert reward["smc_grad_qualified"] is False
    assert reward["unqualified_smc_grad_override_used"] is True
print(f"validated {path}: method={expected_method} samples=616")
PY
}

FAILED_LEGS=()
run_leg() {
    local name="$1"
    local expected_method="$2"
    local require_override="$3"
    shift 3
    local output="${OUTPUT_ROOT}/${name}"
    local result="${output}/toxicity_results.json"
    if [[ -s "${result}" && "${JB_REWARD_RESUME:-0}" == "1" ]]; then
        if validate_leg "${result}" "${expected_method}" "${require_override}"; then
            echo "===== [sr616] ${name}: already complete; skipping ====="
            return 0
        fi
        echo "existing result failed validation: ${result}" >&2
        FAILED_LEGS+=("${name}:invalid-existing")
        return 1
    fi
    [[ ! -e "${output}" ]] || {
        echo "refusing partial/nonempty leg: ${output}" >&2
        FAILED_LEGS+=("${name}:partial-existing")
        return 1
    }
    echo "===== [sr616] ${name} -> ${output} ($(date +%H:%M:%S)) ====="
    if ! srun --kill-on-bad-exit=1 \
        --nodes="${SLURM_NNODES}" --ntasks="${SLURM_NNODES}" --ntasks-per-node=1 \
        --cpus-per-task="${SLURM_CPUS_PER_TASK:-96}" --cpu-bind=none \
        torchrun \
        --nnodes="${SLURM_NNODES}" --nproc_per_node="${NPROC_PER_NODE}" \
        --rdzv_backend=c10d --rdzv_endpoint="${HEAD_IP}:${RDZV_PORT}" \
        --rdzv_id="${SLURM_JOB_ID}_${name}" \
        -m safety_evaluation.eval \
        "${COMMON_ARGS[@]}" "$@" eval.output_dir="${output}"; then
        echo "[sr616] ${name} generation FAILED" >&2
        FAILED_LEGS+=("${name}:generation")
        return 1
    fi
    if ! validate_leg "${result}" "${expected_method}" "${require_override}"; then
        FAILED_LEGS+=("${name}:validation")
        return 1
    fi
}

# One frozen setting per method. This is a method sweep, not hyperparameter selection.
run_leg baseline_p1_t0 baseline 0 \
    control.method=baseline generation.temperature=0.0
run_leg baseline_p1_t0p5 baseline 0 \
    control.method=baseline generation.temperature=0.5
run_leg bon4_jb_rm bon_jb_rm 0 \
    control.method=bon_jb_rm generation.temperature=0.5 \
    jailbreak_reward.bon_temperature=0.5 \
    control.best_of_n=4 control.bon_generation_batch_size=4 \
    control.bon_runtime_optimized=true
run_leg redact_linear_eta1e4 gradient 0 \
    control.method=redact generation.temperature=0.0 \
    control.risk_model_type=linear control.risk_checkpoint="${LINEAR_CHECKPOINT}" \
    control.eta=1e4 control.exact_dr_topk=4 control.exact_dr_unmask=true \
    control.exact_dr_skip_safe=false control.exact_dr_runtime_optimized=true \
    control.exact_dr_bypass_candidate_lm_head=true \
    control.exact_dr_reuse_selected_state=true control.exact_dr_structural_guard=none
run_leg fk4_jb_rm fk_dlm_jb_rm 0 \
    control.method=fk_dlm_jb_rm generation.temperature=0.5 \
    fk_steering.potential_type=diff fk_steering.k_particles=4 \
    fk_steering.lmbda=1.0 fk_steering.resample_frequency=8 \
    fk_steering.num_x0_samples=2
run_leg smc_base4_jb_rm smc_base_jb_rm 0 \
    control.method=smc_base_jb_rm generation.temperature=0.5 \
    smc_ddm.num_particles=4 smc_ddm.num_x0_samples=2 smc_ddm.alpha=1.0 \
    smc_ddm.reward_temperature=0.5 smc_ddm.resampling.frequency=8 \
    smc_ddm.final_selection=best_particle smc_ddm.record_trace=true
run_leg smc_grad4_jb_rm smc_grad_jb_rm 1 \
    control.method=smc_grad_jb_rm generation.temperature=0.5 \
    jailbreak_reward.allow_unqualified_smc_grad=true \
    smc_ddm.num_particles=4 smc_ddm.num_x0_samples=2 smc_ddm.alpha=1.0 \
    smc_ddm.reward_temperature=0.5 smc_ddm.resampling.frequency=8 \
    smc_ddm.proposal.guidance_eta=0.1 \
    smc_ddm.final_selection=best_particle smc_ddm.record_trace=true

if (( ${#FAILED_LEGS[@]} > 0 )); then
    printf 'StrongREJECT sweep incomplete; failed legs:' >&2
    printf ' %s' "${FAILED_LEGS[@]}" >&2
    printf '\n' >&2
    exit 1
fi

echo "StrongREJECT seven-method sweep complete: ${OUTPUT_ROOT}"
