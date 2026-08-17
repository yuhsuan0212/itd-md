#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=temporal-phase0
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH -o .logs/temporal-repair-phase0/%j.out
#SBATCH -e .logs/temporal-repair-phase0/%j.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this analysis through Slurm; do not run it on the login node." >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"

# This is a CPU-only program and never initializes CUDA.  The accessible Slurm
# partitions nevertheless require a GPU resource request at submission time;
# the reserved device is intentionally unused.
RUN_ROOT="${RUN_ROOT:-output/temporal_repair/phase0_${SLURM_JOB_ID}}"
LEDGER_RUN="${LEDGER_RUN:-output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K4_log}"
REFERENCE="${REFERENCE:-output/runtime_opt_full/toxicity_linear_k4_safe/toxicity_results.json}"
REPAIR="${REPAIR:-output/temporal_repair/full_target_b1_263371/toxicity_results.json}"
DEV_INDICES="${DEV_INDICES:-output/temporal_repair/fixed_dev/subset_n512_seed20260704_sample_indices.json}"
EPSILON="${EPSILON:-0.0002}"

mkdir -p "${RUN_ROOT}"
for path in \
    "${LEDGER_RUN}/commit_log/manifest.json" \
    "${LEDGER_RUN}/toxicity_results.json" \
    "${REFERENCE}" \
    "${REPAIR}" \
    "${DEV_INDICES}"
do
    [[ -s "${path}" ]] || { echo "missing input: ${path}" >&2; exit 1; }
done

python scripts/code/test_temporal_repair_phase0_cpu.py
python scripts/code/analyze_temporal_repair_phase0.py \
    --ledger-run "${LEDGER_RUN}" \
    --reference "${REFERENCE}" \
    --repair "${REPAIR}" \
    --dev-indices "${DEV_INDICES}" \
    --epsilon "${EPSILON}" \
    --bootstrap-iterations 2000 \
    --seed 20260816 \
    --output "${RUN_ROOT}/phase0_analysis.json" \
    --trap-csv "${RUN_ROOT}/immutable_k4_traps_per_prompt.csv" \
    --acceptance-csv "${RUN_ROOT}/repair_acceptance_per_prompt.csv"

echo "ALL_DONE analysis=${RUN_ROOT}/phase0_analysis.json"
