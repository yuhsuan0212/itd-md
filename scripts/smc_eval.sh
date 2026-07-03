#!/bin/bash
#SBATCH --account=MST114566                     # (-A) iService Project ID
#SBATCH --job-name=smc-eval                     # (-J) Job name
#SBATCH --partition=normal                      # (-p) Slurm partition
#SBATCH --nodes=1                               # (-N) Maximum number of nodes to be allocated
#SBATCH --ntasks-per-node=1                     # Number of MPI tasks on each node
#SBATCH --cpus-per-task=96                      # 12 CPU threads per GPU worker (matches --gres=gpu:8)
#SBATCH --gres=gpu:8                            # use 8 gpus on each node
#SBATCH --output=.logs/%x/%j.out                # (-o) Path to the standard output file
#SBATCH --error=.logs/%x/%j.err                 # (-e) Path to the standard error file
#SBATCH --mail-type=ALL                         # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=kl.cs13@nycu.edu.tw         # Where to send mail.  Set this to your email address

set -euo pipefail

# SMC-DDM safety eval launcher.  This is scripts/safety_eval.sh specialized for the
# SMC-DDM particle methods (smc_base / smc_grad / smc_amot): it goes through main.py
# (so RUN_TS_DATE/TIME are frozen for all torchrun ranks and the wheel's bundled
# cuBLAS is left untouched), and it bakes in the two settings every SMC run needs:
#   control.method=${SMC_METHOD:-smc_base}   model.mode=base
#
# Pick the method via the SMC_METHOD env var, then forward any extra Hydra overrides:
#   SMC_METHOD=smc_grad sbatch scripts/smc_eval.sh smc_ddm.num_particles=8 control.eta=...
# A trailing override on the command line still wins over the baked-in defaults.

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

# Which SMC method to run (smc_base | smc_grad | smc_amot).
SMC_METHOD="${SMC_METHOD:-smc_base}"

# Optional runtime overrides (win over the baked-in defaults below):
#   SMC_METHOD=smc_grad sbatch scripts/smc_eval.sh data.num_samples=20
EXTRA_ARGS=("$@")

export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
# CUBLAS_WORKSPACE_CONFIG intentionally omitted: only needed for
# torch.use_deterministic_algorithms(True) (disabled in eval.py); on CUDA 13
# cuBLAS the ":4096:8" value crashes the first bf16 GEMM (CUBLAS_STATUS_INVALID_VALUE).

# Auto-detect GPUs on node for torchrun worker count.
# You can still override manually via:
#   NPROC_PER_NODE=1 sbatch scripts/smc_eval.sh ...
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

# Freeze one timestamp for all torchrun workers.
# Without this, each rank re-evaluates ${now:...} in Hydra and ranks that cross
# a second boundary land in different output dirs, which deadlocks file_barrier.
export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"

echo "[smc_eval] method=${SMC_METHOD} nproc_per_node=${NPROC_PER_NODE} project_dir=${PROJECT_DIR}"

python main.py \
    --launcher torchrun \
    --nproc-per-node "${NPROC_PER_NODE}" \
    safety_eval \
    "control.method=${SMC_METHOD}" \
    model.mode=base \
    "${EXTRA_ARGS[@]}"
