#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=terminal-final-dev
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH -o .logs/terminal-remask/%j_final_dev_analysis.out
#SBATCH -e .logs/terminal-remask/%j_final_dev_analysis.err

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this CPU-only analysis through Slurm." >&2
    exit 1
fi
: "${STANDARD_ROOT:?STANDARD_ROOT is required}"
: "${DEEP_ROOT:?DEEP_ROOT is required}"
: "${BUDGET_ROOT:?BUDGET_ROOT is required}"
: "${CONSENSUS_ROOT:?CONSENSUS_ROOT is required}"
: "${ASYM_ROOT:?ASYM_ROOT is required}"
: "${TRUST_ROOT:?TRUST_ROOT is required}"

PROJECT_DIR="${PROJECT_DIR:-/work/kuanglong777/itd-md}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"

REFERENCE="${REFERENCE:-output/runtime_opt_full/toxicity_linear_k4_safe/toxicity_results.json}"
OUTPUT="${OUTPUT:-${ASYM_ROOT}/terminal_final_dev_analysis.json}"

args=(
    --reference "${REFERENCE}"
    --iterations 10000
    --seed 20260816
    --output "${OUTPUT}"
)
for arm in \
    terminal_coord_trap_raw \
    terminal_coord_all_raw \
    terminal_set_trap_raw \
    terminal_suffix16_raw \
    terminal_full_refill_raw \
    terminal_coord_all_control; do
    args+=(--arm "${arm}=${STANDARD_ROOT}/${arm}/toxicity_results.json")
done
for arm in \
    deep_coord_all_k16_r8 \
    deep_set_trap16_m64_t07 \
    deep_suffix32_m64_t07 \
    deep_full_m64_t03 \
    deep_full_m64_t07 \
    deep_full_m64_t10; do
    args+=(--arm "${arm}=${DEEP_ROOT}/${arm}/toxicity_results.json")
done
for arm in \
    deep_coord_trap_k16_r16 \
    deep_coord_trap_k32_r8 \
    deep_coord_trap_k32_r16; do
    args+=(--arm "${arm}=${BUDGET_ROOT}/${arm}/toxicity_results.json")
done
for arm in consensus_polytope consensus_mlp; do
    args+=(--arm "${arm}=${CONSENSUS_ROOT}/${arm}/toxicity_results.json")
done
for arm in asym_polytope asym_mlp; do
    args+=(--arm "${arm}=${ASYM_ROOT}/${arm}/toxicity_results.json")
done
for arm in trust_r0 trust_r1 trust_r2 trust_r4; do
    args+=(--arm "${arm}=${TRUST_ROOT}/${arm}/toxicity_results.json")
done

python scripts/code/analyze_temporal_repair_terminal_combined.py "${args[@]}"
echo "ALL_DONE analysis=${OUTPUT}"
