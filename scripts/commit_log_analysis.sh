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
OUT="${OUT:-output/commit_log_analysis}"

python scripts/code/test_commit_log_analysis.py

python -m analysis.commit_log.driver \
    --redact-k8   "${PROD_ROOT}/llada_redact_k8" \
    --redact-k4   "${PROD_ROOT}/llada_redact_k4" \
    --observer-k8 "${PROD_ROOT}/llada_observer_k8" \
    --dream-redact-k8   "${PROD_ROOT}/dream_redact_k8" \
    --dream-observer-k8 "${PROD_ROOT}/dream_observer_k8" \
    --faith-pairs output/faithfulness_pairs.json \
    --out "${OUT}" \
    "$@"
