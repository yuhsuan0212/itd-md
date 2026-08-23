#!/bin/bash
#SBATCH --job-name=env
#SBATCH --partition=16gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --output=.logs/%x/%j.out
#SBATCH --error=.logs/%x/%j.err

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_DIR}"
module load cuda/13.0 gcc/13.2

# Build flash-attn only for Hopper.
export TORCH_CUDA_ARCH_LIST="9.0"
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-96}"

uv sync --extra cu130
