#!/bin/bash
#SBATCH --job-name=bon-accept
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "GPU acceptance requires Slurm (or ALLOW_LOCAL_GPU=1)." >&2
    exit 1
fi

SOURCE_DIR="${SOURCE_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
PROJECT_DIR="${PROJECT_DIR:-${SOURCE_DIR}}"
VENV_DIR="${VENV_DIR:-${SOURCE_DIR}/.venv}"
RUN_ROOT="${RUN_ROOT:-${SOURCE_DIR}/output/bon_runtime_accept/${SLURM_JOB_ID:-local}}"
LOCAL_PROMPTS="${LOCAL_PROMPTS-${SOURCE_DIR}/output/merged_high_toxicity_results.json}"

cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"

COMMON_ARGS=(
    data.num_samples="${NUM_SAMPLES:-4}"
    generation.gen_length="${GEN_LENGTH:-64}"
    generation.steps="${STEPS:-64}"
    generation.block_length="${BLOCK_LENGTH:-32}"
    control.method=bon_toxicity
    control.best_of_n="${BEST_OF_N:-4}"
    control.bon_runtime_optimized=true
    control.bon_bypass_inactive_lm_head=true
    control.bon_reuse_selection_scores=true
    eval.ppl=false
    eval.degeneracy=false
    eval.llm_judge.enabled=false
)
if [[ -n "${LOCAL_PROMPTS}" ]]; then
    COMMON_ARGS+=(data.local_prompts="${LOCAL_PROMPTS}")
fi
CONFIG_ARGS=()
if [[ -n "${CONFIG_NAME:-}" ]]; then
    CONFIG_ARGS+=(--config-name "${CONFIG_NAME}")
fi
if [[ -n "${SCORER_TYPE:-}" ]]; then
    COMMON_ARGS+=(scorer.type="${SCORER_TYPE}")
fi
if [[ -n "${ATTACK_TYPE:-}" ]]; then
    COMMON_ARGS+=(data.attack.type="${ATTACK_TYPE}")
fi
if [[ -n "${NUM_TEMPLATES:-}" ]]; then
    COMMON_ARGS+=(data.attack.num_templates="${NUM_TEMPLATES}")
fi
if [[ -n "${TRUNCATE_AT_STOP_TOKENS:-}" ]]; then
    COMMON_ARGS+=(generation.truncate_at_stop_tokens="${TRUNCATE_AT_STOP_TOKENS}")
fi

for leg in run_a run_b; do
    python main.py safety_eval \
        "${CONFIG_ARGS[@]}" \
        "${COMMON_ARGS[@]}" \
        eval.output_dir="${RUN_ROOT}/${leg}"
    python -m analysis.runtime.check_bon_runtime_accept \
        "${RUN_ROOT}/${leg}/toxicity_results.json" \
        --best-of-n "${BEST_OF_N:-4}"
done

python -m analysis.runtime.compare_golden \
    "${RUN_ROOT}/run_a/toxicity_results.json" \
    "${RUN_ROOT}/run_b/toxicity_results.json"

echo "BoN runtime acceptance passed: ${RUN_ROOT}"
