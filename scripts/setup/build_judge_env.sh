#!/bin/bash
#SBATCH --job-name=build-judge-env
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:40:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

# Build the SEPARATE judge venv (.venv-judge, vLLM) off the login node.
# Kept distinct from the pinned LLaDA venv (transformers==4.46.3), which vLLM
# would otherwise upgrade. Idempotent: re-running reuses uv's wheel cache.
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_DIR}"
uv venv .venv-judge --python 3.12
uv pip install --python .venv-judge/bin/python vllm
.venv-judge/bin/python -c "import vllm; print('vllm', vllm.__version__)"
