#!/bin/bash
#SBATCH --job-name=linear-compat
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_LOCAL_GPU:-0}" != "1" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        exec sbatch --export=ALL "$0" "$@"
    fi
    echo "Refusing to run GPU smoke outside Slurm. Use sbatch, or set ALLOW_LOCAL_GPU=1." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

RUN_ROOT="${RUN_ROOT:-output/_golden/${RUN_TS_DATE}_${RUN_TS_TIME}_linear_compat}"
NUM_SAMPLES="${NUM_SAMPLES:-4}"

COMMON_ARGS=(
    data.num_samples="${NUM_SAMPLES}"
    generation.gen_length=64
    generation.steps=64
    generation.block_length=32
    control.method=redact
    control.eta=1e8
    control.exact_dr_topk=4
    control.exact_dr_unmask=true
    control.commit_log_dir=commit_log
    eval.ppl=false
    eval.degeneracy=false
    eval.llm_judge.enabled=false
)

run_pair () {
    local backbone="$1" config_name="$2" checkpoint="$3"
    local config_args=()
    if [[ -n "${config_name}" ]]; then
        config_args=(--config-name "${config_name}")
    fi
    for loader in mlp linear; do
        local outdir="${RUN_ROOT}/${backbone}_${loader}"
        python main.py safety_eval \
            "${config_args[@]}" \
            "${COMMON_ARGS[@]}" \
            control.risk_model_type="${loader}" \
            control.risk_checkpoint="${checkpoint}" \
            control.commit_log_aux_type="${loader}" \
            control.commit_log_aux_checkpoint="${checkpoint}" \
            eval.output_dir="${outdir}"
    done
    python -m analysis.runtime.compare_linear_loader_runs \
        "${RUN_ROOT}/${backbone}_mlp" \
        "${RUN_ROOT}/${backbone}_linear"
}

run_pair \
    llada \
    "" \
    output/linear_headswap/time_dependent_mlp_best.pt
run_pair \
    dream \
    dream \
    output/linear_headswap_dream/time_dependent_mlp_best.pt

echo "linear-head legacy compatibility smoke: all OK (${RUN_ROOT})"
