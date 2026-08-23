#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=remask-cycle-audit
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --exclude=25a-hgpn062,25a-hgpn144
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH -o .logs/terminal-remask/%j_cycle_consistency.out
#SBATCH -e .logs/terminal-remask/%j_cycle_consistency.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p .logs/terminal-remask
    exec sbatch --export=ALL "$0" "$@"
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0

OUTPUT="${OUTPUT:-output/temporal_repair/remask_spec_2026-08-19/t0d_cycle_consistency.json}"

python scripts/code/audit_llada_cycle_consistency.py \
    --results output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K4_log/toxicity_results.json \
    --commit-dir output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K4_log/commit_log \
    --model GSAI-ML/LLaDA-8B-Base \
    --device cuda \
    --dtype bfloat16 \
    --trigger-epsilon 0.0002 \
    --block-length 32 \
    --n-pairs 500 \
    --batch-probes 8 \
    --seed 20260819 \
    --output "${OUTPUT}"

echo "ALL_DONE output=${OUTPUT}"
