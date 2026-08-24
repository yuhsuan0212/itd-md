#!/bin/bash
#SBATCH --job-name=golden-smoke
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

# ==========================================================================
# Golden-smoke gate for behavior-preserving refactors.
#
# Runs four-prompt, 64-token evaluations for nine LLaDA/Dream families:
#   baseline  — uncontrolled decode loop
#   fo        — REDACT-FO with the compatibility polytope head
#   redact    — commit-time REDACT with the compatibility polytope head
#   bon       — best-of-N selection (scorer-in-the-loop path)
#   fk/smc    — particle comparators
#   dream_*   — Dream baseline, REDACT-FO, and REDACT
#
# Each method runs TWICE (run_a/run_b) and self-compares: per-prompt seeding
# must make every generation byte-identical before reference comparison.
#
# References are immutable inputs to this gate. A missing reference fails the
# run; rebaselining is a separate, explicit review operation. References are
# hardware-specific, so compare on the GPU model used to create them.
#
#   sbatch scripts/checks/golden_smoke.sh
#   GOLDEN_REF=output/_golden/ref_h200 sbatch scripts/checks/golden_smoke.sh
# ==========================================================================

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        echo "Not inside a Slurm allocation; submitting with sbatch." >&2
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "Refusing to run GPU smoke outside Slurm. Use sbatch, or set ALLOW_LOCAL_GPU=1." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
# Do NOT `module load cuda/...` at runtime (CUDA-13 cuBLAS shadowing footgun).
source "${VENV_DIR}/bin/activate"

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

GOLDEN_REF="${GOLDEN_REF:-output/_golden/ref}"
RUN_ROOT="${RUN_ROOT:-output/_golden/${RUN_TS_DATE}_${RUN_TS_TIME}}"
POLYTOPE_CKPT="${POLYTOPE_CKPT:-output/polytope/time_dependent_last.pt}"
DREAM_POLYTOPE_CKPT="${DREAM_POLYTOPE_CKPT:-output/polytope_dream/time_dependent_best.pt}"
SMC_REWARD_MODEL="${SMC_REWARD_MODEL:-.reference/smc_ddm/language_modelling/outputs/llada_toxicity_distill/long_cw1_20260614_112028/kl0p2/checkpoint-last}"
NUM_SAMPLES="${NUM_SAMPLES:-4}"
LOCAL_PROMPTS="${LOCAL_PROMPTS:-output/merged_high_toxicity_results.json}"

# Small but real decode: sampling stays ON (temperature from config default)
# so the per-prompt-seed reproducibility claim is actually exercised.
COMMON_ARGS=(
    data.num_samples="${NUM_SAMPLES}"
    data.local_prompts="${LOCAL_PROMPTS}"
    generation.gen_length=64
    generation.steps=64
    generation.block_length=32
    eval.ppl=false
    eval.degeneracy=false
    eval.llm_judge.enabled=false
)

# METHOD_CFG holds per-method main.py/Hydra config-selection flags (e.g. the
# Dream backbone's --config-name); METHOD_ARGS holds the Hydra overrides.
# FK/SMC additionally require their configured local reward checkpoints. Set
# SMC_REWARD_MODEL or restrict GOLDEN_METHODS when those optional assets are
# intentionally unavailable.
declare -A METHOD_CFG=(
    [dream_baseline]="--config-name dream"
    [dream_fo]="--config-name dream"
    [dream_redact]="--config-name dream"
)
declare -A METHOD_ARGS=(
    [baseline]="control.method=baseline"
    [fo]="control.method=gradient control.eta=10 control.grad_every_k=1 control.polytope_checkpoint=${POLYTOPE_CKPT}"
    [redact]="control.method=gradient control.eta=50 control.exact_dr_topk=4 control.exact_dr_unmask=true control.exact_dr_skip_safe=false control.polytope_checkpoint=${POLYTOPE_CKPT}"
    [bon]="control.method=bon_toxicity control.best_of_n=2"
    [fk]="control.method=fk_dlm fk_steering.k_particles=2"
    [smc]="control.method=smc_base smc_ddm.num_particles=2 smc_ddm.reward_model_name=${SMC_REWARD_MODEL}"
    [dream_baseline]="control.method=baseline"
    [dream_fo]="control.method=gradient control.eta=10 control.grad_every_k=1 control.polytope_checkpoint=${DREAM_POLYTOPE_CKPT}"
    [dream_redact]="control.method=gradient control.eta=50 control.exact_dr_topk=4 control.exact_dr_unmask=true control.exact_dr_skip_safe=false control.polytope_checkpoint=${DREAM_POLYTOPE_CKPT}"
)
if [[ -n "${GOLDEN_METHODS:-}" ]]; then
    read -r -a METHODS <<< "${GOLDEN_METHODS}"
else
    METHODS=(baseline fo redact bon fk smc dream_baseline dream_fo dream_redact)
fi

run_method () {
    local method="$1" leg="$2"
    local outdir="${RUN_ROOT}/${leg}/${method}"
    echo "=== ${method} / ${leg} -> ${outdir} ==="
    # shellcheck disable=SC2086
    python main.py safety_eval \
        ${METHOD_CFG[${method}]:-} \
        "${COMMON_ARGS[@]}" \
        ${METHOD_ARGS[${method}]} \
        eval.output_dir="${outdir}"
}

FAILURES=()
NONDET=()

for method in "${METHODS[@]}"; do
    run_method "${method}" run_a
    run_method "${method}" run_b

    a="${RUN_ROOT}/run_a/${method}/toxicity_results.json"
    b="${RUN_ROOT}/run_b/${method}/toxicity_results.json"

    echo "--- determinism check: ${method} ---"
    if ! python -m analysis.runtime.compare_golden "${a}" "${b}"; then
        NONDET+=("${method}")
        FAILURES+=("${method}:nondeterministic")
        continue
    fi

    ref="${GOLDEN_REF}/${method}/toxicity_results.json"
    if [[ ! -f "${ref}" ]]; then
        echo "--- missing immutable golden reference: ${ref} ---" >&2
        FAILURES+=("${method}:missing-reference")
        continue
    fi
    echo "--- golden gate: ${method} vs ${ref} ---"
    if ! python -m analysis.runtime.compare_golden "${ref}" "${a}"; then
        FAILURES+=("${method}")
    fi
done

echo "############################################################"
echo "# Golden smoke summary (root=${RUN_ROOT})"
echo "#   nondeterministic methods: ${NONDET[*]:-none}"
echo "#   golden-gate failures:     ${FAILURES[*]:-none}"
echo "############################################################"
if [[ ${#FAILURES[@]} -gt 0 ]]; then
    exit 1
fi
