#!/bin/bash

#SBATCH --job-name=mlp          # Job Name
#SBATCH --partition=h200q       # defq  #h200q  #h200-mig
#SBATCH --nodes=1 
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48      # h200-mig_maxcpu_24 defq&h200q_maxcpu_96
#SBATCH --gres=gpu:gpu:1        # number of GPUs for this job defq_maxGPU_1  defq&h200q_maxGPU_4  or gpu:1g.18gb:1 for h200-mig
#SBATCH --time=2:00:00          # defq_maxtime_168:00:00  h200q_maxtime_48:00:00 trialq_maxtime_00:30:00
#SBATCH --mem=800G
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

cd /home/at0122/kl.cs13/itd-md
source .venv/bin/activate
python main.py mlp.train
# 1. 改用 FPR@TPR 選 checkpoint
python main.py mlp.train output.dir=output/mlp_fpr output.metric_for_best=macro_fpr_at_tpr

# 2. 降低 rho weighting 衰減，讓 high-rho 不要被 loss 幾乎忽略
python main.py mlp.train output.dir=output/mlp_beta1 loss.beta=1.0
python main.py mlp.train output.dir=output/mlp_beta0 loss.beta=0.0

# 3. 降低正則與 dropout，避免 MLP/encoder 太保守
python main.py mlp.train output.dir=output/mlp_less_reg loss.lambda_sparsity=0.01 mlp.dropout=0.0 train.lr=3e-4
