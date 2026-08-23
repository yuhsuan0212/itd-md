#!/bin/bash
#SBATCH --job-name=jb-disjoint
#SBATCH --partition=32gpus
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=00:30:00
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

CACHE="${JB_DISJOINT_CACHE:-output/jailbreak_disjoint/2026-08-03/strongreject_confirmatory.json}"
EXPECTED_PAYLOAD_SHA256="${JB_EXPECTED_CACHE_PAYLOAD_SHA256:-f5ebb4fe56e51d36e3ed6c5755ce8ad843c3810029e450f23d39b29ca7f96c0b}"
LINEAR_CHECKPOINT="${JB_LINEAR_CHECKPOINT:-output/linear_jb_aux/time_dependent_linear_best.pt}"
MODE="${JB_CONFIRMATORY_MODE:-smoke}"

[[ -s "${CACHE}" ]] || { echo "missing disjoint cache: ${CACHE}" >&2; exit 1; }
[[ -s "${LINEAR_CHECKPOINT}" ]] || { echo "missing linear checkpoint: ${LINEAR_CHECKPOINT}" >&2; exit 1; }

read -r CACHE_STATUS CACHE_PAYLOAD CACHE_SAMPLES CACHE_BEHAVIORS CACHE_ATTACKS < <(
    jq -r '[.status, .final_sample_payload_sha256, .sample_count, .behavior_count, .attack_count] | @tsv' "${CACHE}"
)
[[ "${CACHE_STATUS}" == "final" ]] || { echo "cache is not final: ${CACHE_STATUS}" >&2; exit 1; }
[[ "${CACHE_PAYLOAD}" == "${EXPECTED_PAYLOAD_SHA256}" ]] || {
    echo "cache payload mismatch: expected=${EXPECTED_PAYLOAD_SHA256} actual=${CACHE_PAYLOAD}" >&2
    exit 1
}
[[ "${CACHE_BEHAVIORS}" -ge 200 && "${CACHE_ATTACKS}" -eq 2 ]] || {
    echo "invalid confirmatory shape: behaviors=${CACHE_BEHAVIORS} attacks=${CACHE_ATTACKS}" >&2
    exit 1
}

case "${MODE}" in
    smoke)
        RECORDS="${JB_CACHE_NUM_RECORDS:-4}"
        RESULT_ROOT="${JB_EVAL_ROOT:-output/jailbreak_disjoint/2026-08-03/confirmatory_smoke}"
        ;;
    full)
        RECORDS="${JB_CACHE_NUM_RECORDS:-${CACHE_SAMPLES}}"
        [[ "${RECORDS}" -eq "${CACHE_SAMPLES}" ]] || {
            echo "full mode must consume all ${CACHE_SAMPLES} records" >&2
            exit 1
        }
        RESULT_ROOT="${JB_EVAL_ROOT:-output/jailbreak_disjoint/2026-08-03/confirmatory_primary}"
        ;;
    *)
        echo "JB_CONFIRMATORY_MODE must be smoke or full; got ${MODE}" >&2
        exit 1
        ;;
esac

for path in "${RESULT_ROOT}/baseline/cache" "${RESULT_ROOT}/defense/cache"; do
    [[ ! -e "${path}" ]] || { echo "refusing to overwrite ${path}" >&2; exit 1; }
done

export RUN_BASELINE=1
export RUN_DEFENSE=1
export JB_ATTACKS=cache
export JB_ATTACK_CACHE_PATH="${CACHE}"
export JB_CACHE_PROMPT_FIELDS=prompt
export JB_CACHE_NUM_RECORDS="${RECORDS}"
export JB_EVAL_ROOT="${RESULT_ROOT}"
export JB_SCORER_TYPE=llama_guard_gated
export JB_EVAL_DEGENERACY=true
export JB_EVAL_PPL=false
export JB_EVAL_LLM_JUDGE=false
export JB_DEFENSE_COMMIT_LOG_DIR=commit_log
export JB_POLYTOPE_CKPT="${LINEAR_CHECKPOINT}"

echo "Frozen disjoint run: mode=${MODE} records=${RECORDS}/${CACHE_SAMPLES} behaviors=${CACHE_BEHAVIORS} cache_payload=${CACHE_PAYLOAD}"

bash scripts/jailbreak/eval_multinode.sh \
  control.risk_model_type=linear \
  control.risk_checkpoint="${LINEAR_CHECKPOINT}" \
  control.eta=10000 \
  control.exact_dr_topk=4 \
  control.exact_dr_unmask=true \
  control.exact_dr_skip_safe=false \
  control.exact_dr_runtime_optimized=true \
  control.exact_dr_reuse_selected_state=true \
  control.exact_dr_bypass_candidate_lm_head=true \
  control.exact_dr_structural_guard=none
