#!/bin/bash
#SBATCH --job-name=taylor-faith
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

# Linearization-base-point faithfulness diagnostic (single process, 1 GPU).
# Compares the predicted ΔR of ITD's first-order surrogate under three base
# points -- mask embedding (deployed ITD), greedy top-1 token, soft predictive
# mean -- against the true discrete ΔR, per noise bin. Tells us whether
# re-centering the expansion recovers faithfulness at the SAME deployment cost.
#
# Forward / Hydra overrides pass through, e.g.:
#   sbatch scripts/analysis/taylor_faithfulness.sh --num-states 48 --top-k 8
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "${PROJECT_DIR}"
source .venv/bin/activate            # MAIN venv (LLaDA); NOT the judge venv

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"

RESULTS="${RESULTS:-output/safety_evaluation/baseline-eta10_grad_every_k1/2026-06-04/15-26-56/toxicity_results.json}"

python -m analysis.risk.taylor_faithfulness --results "${RESULTS}" "$@"
