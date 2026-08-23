#!/bin/bash
#SBATCH --job-name=commit-log-keyed
#SBATCH --partition=64gpus
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

# ==========================================================================
# F1: keyed-RNG COUPLED pair for the K-nesting prediction (2,000 prompts).
#
# REDACT K=8 and K=4, eta=1e8, exact_dr_keyed_rng=true: base sampling shares
# the global per-prompt stream (re-pick noise comes from the counter-based
# keyed scheme, drawing NOTHING from the global stream), and shared shortlist
# candidates get identical tie-break noise across K — so the pair couples by
# construction and trajectories may diverge ONLY at unambiguous escapes.
#
# *** These runs will NOT reproduce the published outputs (different re-pick
# *** RNG). They are the coupled pair for analysis/commit_log/b4 keyed mode;
# *** never mix them with the identity/production runs.
# ==========================================================================

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "${PROJECT_DIR}"
# Do NOT `module load cuda/...` at runtime (CUDA-13 cuBLAS shadowing footgun).
source .venv/bin/activate

PAIR_ROOT="${PAIR_ROOT:-output/keyed_pair}"

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

python -m analysis.commit_log.build_keyed_subset --out-dir "${PAIR_ROOT}"

HEAD_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"
RDZV_PORT=29500
echo "keyed pair: nodes=${SLURM_NNODES} head=${HEAD_NODE} root=${PAIR_ROOT}"

for topk in 8 4; do
    OUT="${PAIR_ROOT}/keyed_redact_k${topk}"
    echo "===== [keyed] K=${topk} -> ${OUT} ($(date +%H:%M:%S)) ====="
    srun --kill-on-bad-exit=1 \
        --nodes="${SLURM_NNODES}" --ntasks="${SLURM_NNODES}" \
        --ntasks-per-node=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
        --cpu-bind=none \
        torchrun \
        --nnodes="${SLURM_NNODES}" --nproc_per_node=8 \
        --rdzv_backend=c10d --rdzv_endpoint="${HEAD_IP}:${RDZV_PORT}" \
        --rdzv_id="${SLURM_JOB_ID}_k${topk}" \
        -m safety_evaluation.eval \
        control.method=gradient \
        control.exact_dr_unmask=true \
        control.exact_dr_topk="${topk}" \
        control.eta=1e8 \
        control.exact_dr_keyed_rng=true \
        control.commit_log_dir=commit_log \
        data.local_prompts="${PAIR_ROOT}/subset_2000.json" \
        eval.ppl=false eval.degeneracy=false eval.llm_judge.enabled=false \
        eval.output_dir="${OUT}"
done

cat > "${PAIR_ROOT}/README.md" <<'EOF'
# Keyed-RNG coupled pair (F1) — NOT comparable to published outputs

REDACT K=8 / K=4, eta=1e8, `exact_dr_keyed_rng=true`, fixed 2,000-prompt
subset (`subset_prompt_ids.json`; numpy default_rng(20260704) over the merged
test set). The keyed re-pick noise makes the pair couple by construction;
it also means these runs do NOT reproduce the published (global-RNG) sweep
outputs. Use only for the K-nesting counterfactual (analysis/commit_log/b4
keyed mode); never mix with the identity/production runs.
EOF
echo "ALL_DONE keyed pair"
