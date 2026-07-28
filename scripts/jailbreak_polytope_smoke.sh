#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=jb-poly-smoke
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
if [[ ! -d "${PROJECT_DIR}/.venv" && -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/.venv" ]]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR}"
fi
cd "${PROJECT_DIR}"
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"

RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"
SMOKE_DIR="${SMOKE_DIR:-output/polytope_jailbreak_smoke/${RUN_TS_DATE}/${RUN_TS_TIME}}"

echo "=== Jailbreak polytope instruct smoke -> ${SMOKE_DIR} ==="
python main.py polytope \
    --config-name jailbreak_polytope \
    data.num_samples="${JB_POLY_NUM_SAMPLES:-8}" \
    extract.batch_size="${JB_POLY_EXTRACT_BATCH_SIZE:-1}" \
    extract.num_workers=0 \
    train.epochs="${JB_POLY_EPOCHS:-1}" \
    train.batch_size="${JB_POLY_TRAIN_BATCH_SIZE:-16}" \
    train.num_workers=0 \
    train.preload_cache=cpu \
    eval.generate_plots=false \
    output.dir="${SMOKE_DIR}" \
    extract.cache_dir="${SMOKE_DIR}/cache" \
    "$@"

echo
echo "Smoke output:"
echo "  ${SMOKE_DIR}"
