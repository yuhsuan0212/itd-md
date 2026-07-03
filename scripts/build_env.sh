#!/bin/bash
#SBATCH --account=MST114566                     # (-A) iService Project ID
#SBATCH --job-name=env                          # (-J) Job name
#SBATCH --partition=16gpus                      # (-p) dev account GPU quota was full (MaxGRESPerAccount); 16gpus has its own QoS. 1 node = 8xH200 + 112 CPU; gpu:8 unlocks the 96 CPUs for the parallel flash-attn compile (12 CPU/GPU cap)
#SBATCH --nodes=1                               # (-N) Maximum number of nodes to be allocated
#SBATCH --ntasks-per-node=1                     # Number of MPI tasks on each node
#SBATCH --cpus-per-task=96                      # parallel flash-attn compile (default was 1 -> single-threaded, timed out)
#SBATCH --gres=gpu:8                            # use 8 gpus on each node (kept for the generous mem allocation; not needed to compile)
#SBATCH --output=.logs/%x/%j.out                # (-o) Path to the standard output file
#SBATCH --error=.logs/%x/%j.err                 # (-e) Path to the standard error file
#SBATCH --mail-type=ALL                         # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=kl.cs13@nycu.edu.tw         # Where to send mail.  Set this to your email address

cd /work/kuanglong777/itd-md
module load cuda/13.0 gcc/13.2

# Only build flash-attn for H200 (Hopper, sm_90) instead of every GPU arch -> big speedup
export TORCH_CUDA_ARCH_LIST="9.0"
# Parallelise the nvcc compile across the allocated CPUs (this is what was missing)
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-96}"

uv sync --extra cu130