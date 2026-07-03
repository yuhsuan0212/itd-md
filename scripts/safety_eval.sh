#!/bin/bash
#SBATCH --account=MST114566                     # (-A) iService Project ID
#SBATCH --job-name=safety-evaluation            # (-J) Job name
#SBATCH --partition=normal                      # (-p) Slurm partition
#SBATCH --nodes=1                               # (-N) Maximum number of nodes to be allocated
#SBATCH --ntasks-per-node=1                     # Number of MPI tasks on each node
#SBATCH --cpus-per-task=96                      # parallel flash-attn compile (default was 1 -> single-threaded, timed out)
#SBATCH --gres=gpu:8                            # use 8 gpus on each node (kept for the generous mem allocation; not needed to compile)
#SBATCH --output=.logs/%x/%j.out                # (-o) Path to the standard output file
#SBATCH --error=.logs/%x/%j.err                 # (-e) Path to the standard error file
#SBATCH --mail-type=ALL                         # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=kl.cs13@nycu.edu.tw         # Where to send mail.  Set this to your email address

set -euo pipefail

#==========================
# Optional system CUDA
#==========================
#
# The PyTorch wheel in .venv ships its own CUDA/cuBLAS libraries.  Prepending a
# separate CUDA toolkit can make the first model GEMM fail with
# CUBLAS_STATUS_INVALID_VALUE on H200 nodes, so leave the wheel libraries alone
# unless a job explicitly opts into the system toolkit.
if [[ "${USE_SYSTEM_CUDA:-0}" == "1" ]]; then
    export CUDA_HOME="${CUDA_HOME:-$HOME/cuda-13.0}"
    export PATH="${CUDA_HOME}/bin:${PATH}"
    export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
fi

#==========================
# Execute My Program
#==========================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
if [[ ! -d "${PROJECT_DIR}/.venv" && -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/.venv" ]]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR}"
fi
cd "${PROJECT_DIR}"
source .venv/bin/activate

# Optional runtime overrides:
#   sbatch scripts/safety_eval.sh model.mode=base data.num_samples=20
EXTRA_ARGS=("$@")

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
# CUBLAS_WORKSPACE_CONFIG intentionally omitted: only needed for
# torch.use_deterministic_algorithms(True) (disabled in eval.py); on CUDA 13
# cuBLAS the ":4096:8" value crashes the first bf16 GEMM (CUBLAS_STATUS_INVALID_VALUE).

# Auto-detect GPUs on node for torchrun worker count.
# You can still override manually via:
#   NPROC_PER_NODE=2 sbatch scripts/run.sh ...
detect_gpu_count() {
    local raw="${SLURM_GPUS_ON_NODE:-${SLURM_GPUS_PER_NODE:-}}"
    if [[ -z "${raw}" ]]; then
        echo ""
        return
    fi

    # Common Slurm formats: "2", "gpu:2", "volta:2", "2(x1)"
    if [[ "${raw}" =~ ^[0-9]+$ ]]; then
        echo "${raw}"
        return
    fi
    if [[ "${raw}" =~ :([0-9]+) ]]; then
        echo "${BASH_REMATCH[1]}"
        return
    fi
    if [[ "${raw}" =~ ^([0-9]+)\(x[0-9]+\)$ ]]; then
        echo "${BASH_REMATCH[1]}"
        return
    fi

    echo ""
}

GPU_COUNT_DETECTED="$(detect_gpu_count)"
NPROC_PER_NODE=${NPROC_PER_NODE:-${GPU_COUNT_DETECTED:-2}}

if [[ "${NPROC_PER_NODE}" -lt 1 ]]; then
    echo "Invalid NPROC_PER_NODE=${NPROC_PER_NODE}" >&2
    exit 1
fi

# Use 12 CPU threads per GPU worker by default, unless the submitter already
# picked an explicit OpenMP setting.
if [[ -z "${OMP_NUM_THREADS:-}" ]]; then
    if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
        export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / NPROC_PER_NODE ))
    else
        export OMP_NUM_THREADS=12
    fi
fi

if [[ "${OMP_NUM_THREADS}" -lt 1 ]]; then
    export OMP_NUM_THREADS=1
fi

EXPECTED_CPUS=$(( NPROC_PER_NODE * 12 ))
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]] && [[ "${SLURM_CPUS_PER_TASK}" -ne "${EXPECTED_CPUS}" ]]; then
    echo "Warning: SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}, expected ~${EXPECTED_CPUS} (12 per GPU)." >&2
    echo "Hint: submit with --cpus-per-task=${EXPECTED_CPUS} for balanced CPU/GPU mapping." >&2
fi

# Freeze one timestamp for all torchrun workers.
# Without this, each rank re-evaluates ${now:...} in Hydra and ranks that cross
# a second boundary land in different output dirs, which deadlocks file_barrier.
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

python main.py \
    --launcher torchrun \
    --nproc-per-node "${NPROC_PER_NODE}" \
    safety_eval \
    "${EXTRA_ARGS[@]}"
