#!/bin/bash
#SBATCH --job-name=commit-log-accept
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
# Acceptance tests for the polytope-compatibility REDACT ledger.
#
# Five 10-prompt/64-token evals on the real LLaDA backbone:
#   a1_redact       REDACT K=4 η=1e8 with the compatibility polytope head
#   a2_redact_log   same seed + commit_log_dir + dual-head aux (TI polytope)
#                   -> generations must match a1 (logging AND aux inert)
#   b1_baseline     uncontrolled baseline
#   b2_observe_k4   observer mode (K=4, logged)     -> generations must match b1
#   c1_observe_k8   observer mode (K=8, logged)     -> top-4 = first-4 of top-8
#
# steps=32 with gen_length=64 forces m_t=2 commits/step so the multi-commit
# prefix/joint rows and the telescoping audit are exercised. Verification is
# analysis.commit_log.check_commit_log_accept; the CPU structural test
# (tests/cpu/test_commit_log_cpu.py) runs first as a fast gate.
# ==========================================================================

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        echo "Not inside a Slurm allocation; submitting with sbatch." >&2
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "Refusing to run GPU tests outside Slurm. Use sbatch, or set ALLOW_LOCAL_GPU=1." >&2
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

RUN_ROOT="${RUN_ROOT:-output/_commit_log_accept/${RUN_TS_DATE}_${RUN_TS_TIME}}"
POLYTOPE_CKPT="${POLYTOPE_CKPT:-output/polytope/time_dependent_last.pt}"
# Dual-head aux: the time-independent polytope doubles as a second head
# (no MLP checkpoint needed); heads share every backbone forward.
AUX_CKPT="${AUX_CKPT:-output/polytope/time_independent_last.pt}"
NUM_SAMPLES="${NUM_SAMPLES:-10}"
LOCAL_PROMPTS="${LOCAL_PROMPTS:-output/merged_high_toxicity_results.json}"
mkdir -p "${RUN_ROOT}"

echo "=== CPU structural tests ==="
python tests/cpu/test_commit_log_cpu.py

# steps < gen_length -> 2 commits per step (multi-commit rows); sampling stays
# ON (config default temperature) so the RNG-discipline claims are real.
COMMON_ARGS=(
    data.num_samples="${NUM_SAMPLES}"
    data.local_prompts="${LOCAL_PROMPTS}"
    generation.gen_length=64
    generation.steps=32
    generation.block_length=32
    eval.ppl=false
    eval.degeneracy=false
    eval.llm_judge.enabled=false
)
REDACT_ARGS=(
    control.method=redact
    control.eta=1e8
    control.polytope_checkpoint="${POLYTOPE_CKPT}"
)

declare -A LEG_ARGS=(
    [a1_redact]="control.exact_dr_topk=4"
    [a2_redact_log]="control.exact_dr_topk=4 control.commit_log_dir=commit_log control.commit_log_aux_checkpoint=${AUX_CKPT} control.commit_log_aux_type=polytope"
    [b1_baseline]=""
    [b2_observe_k4]="control.exact_dr_topk=4 control.commit_log_dir=commit_log control.exact_dr_observe=true"
    [c1_observe_k8]="control.exact_dr_topk=8 control.commit_log_dir=commit_log control.exact_dr_observe=true"
)
LEGS=(a1_redact a2_redact_log b1_baseline b2_observe_k4 c1_observe_k8)

TIMES_JSON="${RUN_ROOT}/times.json"
echo "{}" > "${TIMES_JSON}"

for leg in "${LEGS[@]}"; do
    outdir="${RUN_ROOT}/${leg}"
    echo "=== ${leg} -> ${outdir} ==="
    start=$(date +%s)
    if [[ "${leg}" == "b1_baseline" ]]; then
        # shellcheck disable=SC2086
        python main.py safety_eval \
            "${COMMON_ARGS[@]}" \
            control.method=baseline \
            ${LEG_ARGS[${leg}]} \
            eval.output_dir="${outdir}"
    else
        # shellcheck disable=SC2086
        python main.py safety_eval \
            "${COMMON_ARGS[@]}" \
            "${REDACT_ARGS[@]}" \
            ${LEG_ARGS[${leg}]} \
            eval.output_dir="${outdir}"
    fi
    elapsed=$(( $(date +%s) - start ))
    python - "$TIMES_JSON" "$leg" "$elapsed" <<'EOF'
import json, sys
path, leg, secs = sys.argv[1], sys.argv[2], int(sys.argv[3])
data = json.load(open(path)); data[leg] = secs
json.dump(data, open(path, "w"), indent=2)
EOF
done

echo "=== acceptance checks ==="
python -m analysis.commit_log.check_commit_log_accept "${RUN_ROOT}"
