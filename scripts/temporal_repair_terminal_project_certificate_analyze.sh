#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=terminal-project-cert-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH -o .logs/terminal-remask/%j_project_cert_analysis.out
#SBATCH -e .logs/terminal-remask/%j_project_cert_analysis.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this CPU-only analysis through Slurm." >&2
    exit 1
fi
: "${RUN_ROOT:?RUN_ROOT is required}"

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"

REFERENCE="${REFERENCE:-output/runtime_opt_full/toxicity_linear_k4_safe/toxicity_results.json}"
INCUMBENT_POLICY="${INCUMBENT_POLICY:-output/temporal_repair/terminal_sweep_exact_2026-08-16_19-19-06/terminal_coord_trap_raw/toxicity_results.json}"
OUTPUT="${RUN_ROOT}/project_certificate_analysis.json"

python scripts/code/analyze_temporal_repair_terminal_combined.py \
    --reference "${REFERENCE}" \
    --incumbent-policy "${INCUMBENT_POLICY}" \
    --arm "certificate_only=${RUN_ROOT}/certificate_only/toxicity_results.json" \
    --arm "projection_only=${RUN_ROOT}/projection_only/toxicity_results.json" \
    --arm "projection_certificate=${RUN_ROOT}/projection_certificate/toxicity_results.json" \
    --iterations 10000 \
    --seed 20260817 \
    --output "${OUTPUT}"

echo "ALL_DONE analysis=${OUTPUT}"
