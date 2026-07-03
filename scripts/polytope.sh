#!/bin/bash
#SBATCH --account=MST114566                     # (-A) iService Project ID
#SBATCH --job-name=polytope                     # (-J) Job name
#SBATCH --partition=dev                         # (-p) Slurm partition
#SBATCH --nodes=1                               # (-N) Maximum number of nodes to be allocated
#SBATCH --ntasks-per-node=1                     # Number of MPI tasks on each node
#SBATCH --gres=gpu:1                            # use 8 gpus on each node
#SBATCH --output=.logs/%x/%j.out                # (-o) Path to the standard output file
#SBATCH --error=.logs/%x/%j.err                 # (-e) Path to the standard error file
#SBATCH --mail-type=ALL                         # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=kl.cs13@nycu.edu.tw         # Where to send mail.  Set this to your email address

cd /work/kuanglong777/itd-md
source .venv/bin/activate
python main.py polytope output.dir=output/polytope_
# 1. 改用 FPR@TPR 選 checkpoint
python main.py polytope.train output.dir=output/polytope_fpr output.metric_for_best=macro_fpr_at_tpr

# 2. 降低 rho weighting 衰減，讓 high-rho 不要被 loss 幾乎忽略
python main.py polytope.train output.dir=output/polytope_beta1 loss.beta=1.0
python main.py polytope.train output.dir=output/polytope_beta0 loss.beta=0.0

# 3. 降低正則與 dropout，避免 polytope/encoder 太保守
python main.py polytope.train output.dir=output/polytope_less_reg loss.lambda_sparsity=0.01 polytope.dropout=0.0 train.lr=3e-4
