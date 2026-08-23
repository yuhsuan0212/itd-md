#!/bin/bash
#SBATCH --account=MST114566
#SBATCH --job-name=terminal-frontier-analysis
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH -o .logs/terminal-remask/%j_frontier_analysis.out
#SBATCH -e .logs/terminal-remask/%j_frontier_analysis.err

set -euo pipefail
cd /work/kuanglong777/itd-md
source .venv/bin/activate

python scripts/code/analyze_temporal_repair_frontier.py \
    --base output/sweeps/2026-06-18_21-46-17_methods_g1/baseline/toxicity_results.json \
    --k4 output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K4_log/toxicity_results.json \
    --k8 output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K8_log/toxicity_results.json \
    --k4-terminal output/temporal_repair/terminal_full_terminal_coord_trap_raw_268244/toxicity_results.json \
    --k8-terminal output/temporal_repair/k8_composition_calibrated_2026-08-18/full/k8_terminal_k16_r8/toxicity_results.json \
    --k16 output/sweeps/2026-08-18_redact_k16_full/toxicity_results.json \
    --k4-judge output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K4_log/judge_results.json \
    --k8-judge output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K8_log/judge_results.json \
    --k4-terminal-judge output/temporal_repair/terminal_full_terminal_coord_trap_raw_268244/judge_results_terminal_lenient.json \
    --k8-terminal-judge output/temporal_repair/k8_composition_calibrated_2026-08-18/full/k8_terminal_k16_r8/judge_results_k8_terminal_lenient.json \
    --k16-judge output/sweeps/2026-08-18_redact_k16_full/judge_results_k16_lenient.json \
    --output output/temporal_repair/frontier_2026-08-18.json

echo "ALL_DONE output=output/temporal_repair/frontier_2026-08-18.json"
