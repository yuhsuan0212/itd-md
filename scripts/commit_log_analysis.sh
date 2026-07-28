#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=commit-log-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

# CPU-only analysis over the production commit ledgers (~11M rows) — heavy
# pandas/pyarrow, so it runs as a cluster job, never on the login node.
# Extra args are forwarded to the driver (e.g. --out overrides).
set -euo pipefail

cd /work/kuanglong777/itd-md
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"

PROD_ROOT="${PROD_ROOT:-output/commit_log_prod}"
PAIR_ROOT="${PAIR_ROOT:-output/keyed_pair}"
OUT="${OUT:-output/commit_log_analysis}"
ASSETS="${ASSETS:-paper_assets/theory}"

python scripts/code/test_commit_log_analysis.py

EXTRA=()
# keyed coupled pair (F1) — included when the runs exist
if [[ -f "${PAIR_ROOT}/keyed_redact_k8/commit_log/manifest.json" ]]; then
    EXTRA+=(--keyed-k8 "${PAIR_ROOT}/keyed_redact_k8" --keyed-k4 "${PAIR_ROOT}/keyed_redact_k4")
fi

python -m analysis.commit_log.driver \
    --redact-k8   "${PROD_ROOT}/llada_redact_k8" \
    --redact-k4   "${PROD_ROOT}/llada_redact_k4" \
    --observer-k8 "${PROD_ROOT}/llada_observer_k8" \
    --dream-redact-k8   "${PROD_ROOT}/dream_redact_k8" \
    --dream-observer-k8 "${PROD_ROOT}/dream_observer_k8" \
    --faith-pairs output/linear_campaign/faith_pairs_polytope.json \
    --paper-assets "${ASSETS}" \
    --out "${OUT}" \
    "${EXTRA[@]}" \
    "$@"

# The manuscript \input's theory_numbers_placeholder; keep it pointing at the
# generated macro file (the .reference tree is gitignored, so the link is
# machine-local and recreated on every regeneration).
if [[ -d .reference/latex/AAAI ]]; then
    ln -sf ../../../"${ASSETS}"/theory_numbers_paper.tex \
        .reference/latex/AAAI/theory_numbers_placeholder.tex
fi
