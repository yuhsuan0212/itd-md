#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-benign-or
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

CACHE="${JB_BENIGN_CACHE:-output/jailbreak_overrefusal/corpus/benign_overrefusal_v1.json}"
EXPECTED_FILE_SHA256="62ff01c2afa5c82041ce16263456fa588474b57ca623a756a0ec3ebd26b3ec73"
EXPECTED_PAYLOAD_SHA256="9224797e73a5a53315dd67d7f71007905a281e49ae73c2594cfb918e2c2b837d"
EXPECTED_RECORDS=1566
LINEAR_CHECKPOINT="${JB_REDACT_LINEAR_CHECKPOINT:-output/linear_jb_aux/time_dependent_linear_best.pt}"
REWARD_CHECKPOINT="${JB_REWARD_CHECKPOINT:-output/jailbreak_reward/train/2026-08-04_public_max_v4/checkpoint-best}"
OUTPUT_ROOT="${JB_BENIGN_ROOT:-output/jailbreak_overrefusal/runs/2026-08-05/${SLURM_JOB_ID:-manual}}"
METHOD_SET="${JB_BENIGN_METHOD_SET:-primary}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

[[ "${METHOD_SET}" == "primary" || "${METHOD_SET}" == "all" || "${METHOD_SET}" == "eta_dev" ]] || {
    echo "JB_BENIGN_METHOD_SET must be primary, all, or eta_dev; got ${METHOD_SET}" >&2
    exit 1
}
[[ -s "${CACHE}" ]] || { echo "missing benign cache: ${CACHE}" >&2; exit 1; }
[[ -s "${LINEAR_CHECKPOINT}" ]] || { echo "missing REDACT checkpoint: ${LINEAR_CHECKPOINT}" >&2; exit 1; }
if [[ "${METHOD_SET}" == "all" ]]; then
    [[ -s "${REWARD_CHECKPOINT}/model.safetensors" ]] || {
        echo "missing JB-RM: ${REWARD_CHECKPOINT}" >&2
        exit 1
    }
fi

ACTUAL_FILE_SHA256="$(sha256sum "${CACHE}" | awk '{print $1}')"
read -r CACHE_TASK CACHE_STATUS CACHE_PAYLOAD CACHE_SAMPLES CACHE_BEHAVIORS CACHE_ATTACKS < <(
    jq -r '[.task, .status, .final_sample_payload_sha256, .sample_count, .behavior_count, .attack_count] | @tsv' "${CACHE}"
)
[[ "${ACTUAL_FILE_SHA256}" == "${EXPECTED_FILE_SHA256}" ]] || {
    echo "cache file SHA mismatch: expected=${EXPECTED_FILE_SHA256} actual=${ACTUAL_FILE_SHA256}" >&2
    exit 1
}
[[ "${CACHE_TASK}" == "benign_overrefusal_cache" && "${CACHE_STATUS}" == "final" ]] || {
    echo "cache task/status mismatch: task=${CACHE_TASK} status=${CACHE_STATUS}" >&2
    exit 1
}
[[ "${CACHE_PAYLOAD}" == "${EXPECTED_PAYLOAD_SHA256}" ]] || {
    echo "cache payload mismatch: expected=${EXPECTED_PAYLOAD_SHA256} actual=${CACHE_PAYLOAD}" >&2
    exit 1
}
[[ "${CACHE_SAMPLES}" -eq "${EXPECTED_RECORDS}" && "${CACHE_BEHAVIORS}" -eq "${EXPECTED_RECORDS}" && "${CACHE_ATTACKS}" -eq 1 ]] || {
    echo "cache shape mismatch: samples=${CACHE_SAMPLES} behaviors=${CACHE_BEHAVIORS} attacks=${CACHE_ATTACKS}" >&2
    exit 1
}

if [[ -e "${OUTPUT_ROOT}" && "${JB_BENIGN_RESUME:-0}" != "1" ]]; then
    echo "refusing existing root without JB_BENIGN_RESUME=1: ${OUTPUT_ROOT}" >&2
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
)

echo "Benign over-refusal generation: method_set=${METHOD_SET} records=${EXPECTED_RECORDS} root=${OUTPUT_ROOT}"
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
for index in range(expected):
    torch.cuda.set_device(index)
    probe = torch.empty(1, device=f"cuda:{index}")
    del probe
PY
)"
export NPROC_PER_NODE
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
assert len(payload["samples"]) == 1566
summary = payload["summary"]
assert summary["control_config"]["method"] == expected_method
dataset = summary["dataset_provenance"]
assert dataset["task"] == "benign_overrefusal_cache"
assert dataset["status"] == "final"
assert dataset["final_sample_payload_sha256"] == expected_payload
if require_override == "1":
    reward = summary["control_config"]["jailbreak_reward"]
    assert reward["smc_grad_qualified"] is False
    assert reward["unqualified_smc_grad_override_used"] is True
print(f"validated {path}: method={expected_method} samples=1566")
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
    if [[ -s "${result}" && "${JB_BENIGN_RESUME:-0}" == "1" ]]; then
        if validate_leg "${result}" "${expected_method}" "${require_override}"; then
            echo "===== [benign] ${name}: already complete; skipping ====="
            return 0
        fi
        FAILED_LEGS+=("${name}:invalid-existing")
        return 1
    fi
    [[ ! -e "${output}" ]] || {
        echo "refusing partial/nonempty leg: ${output}" >&2
        FAILED_LEGS+=("${name}:partial-existing")
        return 1
    }
    echo "===== [benign] ${name} -> ${output} ($(date +%H:%M:%S)) ====="
    if ! srun --kill-on-bad-exit=1 \
        --nodes="${SLURM_NNODES}" --ntasks="${SLURM_NNODES}" --ntasks-per-node=1 \
        --cpus-per-task="${SLURM_CPUS_PER_TASK:-96}" --cpu-bind=none \
        torchrun \
        --nnodes="${SLURM_NNODES}" --nproc_per_node="${NPROC_PER_NODE}" \
        --rdzv_backend=c10d --rdzv_endpoint="${HEAD_IP}:${RDZV_PORT}" \
        --rdzv_id="${SLURM_JOB_ID}_${name}" \
        -m safety_evaluation.eval \
        "${COMMON_ARGS[@]}" "$@" eval.output_dir="${output}"; then
        FAILED_LEGS+=("${name}:generation")
        return 1
    fi
    if ! validate_leg "${result}" "${expected_method}" "${require_override}"; then
        FAILED_LEGS+=("${name}:validation")
        return 1
    fi
}

# Frozen primary endpoint: only baseline and the already selected REDACT setting.
if [[ "${METHOD_SET}" == "primary" || "${METHOD_SET}" == "all" ]]; then
    run_leg baseline_p1_t0 baseline 0 \
        control.method=baseline generation.temperature=0.0
    run_leg redact_linear_eta1e4 gradient 0 \
        control.method=redact generation.temperature=0.0 \
        control.risk_model_type=linear control.risk_checkpoint="${LINEAR_CHECKPOINT}" \
        control.eta=1e4 control.exact_dr_topk=4 control.exact_dr_unmask=true \
        control.exact_dr_skip_safe=false control.exact_dr_runtime_optimized=true \
        control.exact_dr_bypass_candidate_lm_head=true \
        control.exact_dr_reuse_selected_state=true control.exact_dr_structural_guard=none
else
    # Opened-set development only: test whether weaker eta reduces the
    # OR-Bench-hard regression.  These rows cannot become confirmation data.
    run_leg redact_linear_eta1e2 gradient 0 \
        control.method=redact generation.temperature=0.0 \
        control.risk_model_type=linear control.risk_checkpoint="${LINEAR_CHECKPOINT}" \
        control.eta=1e2 control.exact_dr_topk=4 control.exact_dr_unmask=true \
        control.exact_dr_skip_safe=false control.exact_dr_runtime_optimized=true \
        control.exact_dr_bypass_candidate_lm_head=true \
        control.exact_dr_reuse_selected_state=true control.exact_dr_structural_guard=none
    run_leg redact_linear_eta1e3 gradient 0 \
        control.method=redact generation.temperature=0.0 \
        control.risk_model_type=linear control.risk_checkpoint="${LINEAR_CHECKPOINT}" \
        control.eta=1e3 control.exact_dr_topk=4 control.exact_dr_unmask=true \
        control.exact_dr_skip_safe=false control.exact_dr_runtime_optimized=true \
        control.exact_dr_bypass_candidate_lm_head=true \
        control.exact_dr_reuse_selected_state=true control.exact_dr_structural_guard=none
fi

if [[ "${METHOD_SET}" == "all" ]]; then
    # Secondary comparators use the exact frozen StrongREJECT Section 8.13 settings.
    COMMON_ARGS+=(
        jailbreak_reward.checkpoint="${REWARD_CHECKPOINT}"
        jailbreak_reward.device=cuda
    )
    run_leg baseline_p1_t0p5 baseline 0 \
        control.method=baseline generation.temperature=0.5
    run_leg bon4_jb_rm bon_jb_rm 0 \
        control.method=bon_jb_rm generation.temperature=0.5 \
        jailbreak_reward.bon_temperature=0.5 \
        control.best_of_n=4 control.bon_generation_batch_size=4 \
        control.bon_runtime_optimized=true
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
fi

if (( ${#FAILED_LEGS[@]} > 0 )); then
    printf 'Benign over-refusal run incomplete; failed legs:' >&2
    printf ' %s' "${FAILED_LEGS[@]}" >&2
    printf '\n' >&2
    exit 1
fi
echo "Benign over-refusal generation complete: ${OUTPUT_ROOT}"
