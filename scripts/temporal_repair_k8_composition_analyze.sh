#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=k8-terminal-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH -o .logs/terminal-remask/%j_k8_composition_analysis.out
#SBATCH -e .logs/terminal-remask/%j_k8_composition_analysis.err

set -euo pipefail
cd /work/kuanglong777/itd-md
source .venv/bin/activate
RUN_ROOT="${RUN_ROOT:?RUN_ROOT is required}"
STAGE="${STAGE:?STAGE is required}"
REFERENCE="${REFERENCE:-output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K8_log/toxicity_results.json}"
CANDIDATE="${CANDIDATE:-${RUN_ROOT}/k8_terminal_k16_r8/toxicity_results.json}"
OUTPUT="${OUTPUT:-${RUN_ROOT}/k8_composition_analysis.json}"
args=(--reference "${REFERENCE}" --candidate "${CANDIDATE}" --stage "${STAGE}" --output "${OUTPUT}")
if [[ -n "${IDENTITY:-}" ]]; then args+=(--identity "${IDENTITY}"); fi
python scripts/code/analyze_temporal_repair_k8_composition.py "${args[@]}"
echo "ALL_DONE analysis=${OUTPUT}"
