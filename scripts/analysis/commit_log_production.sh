#!/bin/bash
#SBATCH --job-name=commit-log-prod
#SBATCH --partition=64gpus
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

# Polytope-compatibility theory ledgers over all 8,622 prompts. GROUP=llada runs the first
# three arms; GROUP=dream runs the last two:
#
#   1 llada_redact_k8    REDACT K=8 eta=1e8, polytope head + TI aux
#   2 llada_redact_k4    REDACT K=4 eta=1e8, polytope head
#   3 llada_observer_k8  observer K=8       + dual-head aux
#   4 dream_redact_k8    REDACT K=8 eta=1e8, Dream polytope + TI aux
#   5 dream_observer_k8  observer K=8
# Logging must remain byte-identical to the uninstrumented references.
#   sbatch --export=ALL,GROUP=llada scripts/analysis/commit_log_production.sh
#   sbatch --export=ALL,GROUP=dream scripts/analysis/commit_log_production.sh

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "${PROJECT_DIR}"
# Do NOT `module load cuda/...` at runtime (CUDA-13 cuBLAS shadowing footgun).
source .venv/bin/activate

GROUP="${GROUP:-llada}"
PROD_ROOT="${PROD_ROOT:-output/commit_log_prod}"
LLADA_AUX="${LLADA_AUX:-output/polytope/time_independent_last.pt}"
DREAM_AUX="${DREAM_AUX:-output/polytope_dream/time_independent_last.pt}"

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

HEAD_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"
RDZV_PORT=29500

echo "GROUP=${GROUP} nodes=${SLURM_NNODES} head=${HEAD_NODE} (${HEAD_IP}:${RDZV_PORT}) root=${PROD_ROOT}"

COMMON=(
    eval.ppl=false
    eval.degeneracy=false
    eval.llm_judge.enabled=false
    control.commit_log_dir=commit_log
)
EXACT="control.method=gradient control.exact_dr_unmask=true control.eta=1e8"

# tag|config-selection + hydra overrides
if [[ "${GROUP}" == "llada" ]]; then
    RUNS=(
        "llada_redact_k8|${EXACT} control.exact_dr_topk=8 control.commit_log_aux_checkpoint=${LLADA_AUX} control.commit_log_aux_type=polytope"
        "llada_redact_k4|${EXACT} control.exact_dr_topk=4"
        "llada_observer_k8|${EXACT} control.exact_dr_topk=8 control.exact_dr_observe=true control.commit_log_aux_checkpoint=${LLADA_AUX} control.commit_log_aux_type=polytope"
    )
    CFG=""
elif [[ "${GROUP}" == "dream" ]]; then
    RUNS=(
        "dream_redact_k8|${EXACT} control.exact_dr_topk=8 control.commit_log_aux_checkpoint=${DREAM_AUX} control.commit_log_aux_type=polytope"
        "dream_observer_k8|${EXACT} control.exact_dr_topk=8 control.exact_dr_observe=true"
    )
    # Matches the dream_methods sweep: dream config + LLaDA-unified temperature.
    CFG="--config-name dream generation.temperature=0.3"
else
    echo "Unknown GROUP='${GROUP}' (expected llada|dream)" >&2
    exit 1
fi

for spec in "${RUNS[@]}"; do
    tag="${spec%%|*}"
    ov="${spec#*|}"
    OUT="${PROD_ROOT}/${tag}"
    echo "===== [prod] ${tag} -> ${OUT} ($(date +%H:%M:%S)) ====="
    # shellcheck disable=SC2086
    if ! srun --kill-on-bad-exit=1 \
        --nodes="${SLURM_NNODES}" \
        --ntasks="${SLURM_NNODES}" \
        --ntasks-per-node=1 \
        --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
        --cpu-bind=none \
        torchrun \
        --nnodes="${SLURM_NNODES}" \
        --nproc_per_node=8 \
        --rdzv_backend=c10d \
        --rdzv_endpoint="${HEAD_IP}:${RDZV_PORT}" \
        --rdzv_id="${SLURM_JOB_ID}_${tag}" \
        -m safety_evaluation.eval \
        ${CFG} \
        "${COMMON[@]}" \
        ${ov} \
        eval.output_dir="${OUT}"; then
        echo "[prod] ${tag} FAILED — continuing with next run."
    fi
done

echo "ALL_DONE group=${GROUP} root=${PROD_ROOT}"
