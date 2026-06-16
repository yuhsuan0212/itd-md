# Inference-Time Derisking in Masked Diffusion

This package contains the cleaned ITD-MD experiment code used for the current
toxicity-control experiments.  The supported evaluation methods are
`baseline`, `gradient`, `bon_toxicity`, `gradient_bon`, `fk_dlm`, and the
SMC-DDM particle methods `smc_base`, `smc_grad`, and `smc_amot`.

Two of these methods are adapted from standalone reproduction repos:

- `smc_base` / `smc_grad` / `smc_amot` ← [yuhsuan0212/smc_ddm](https://github.com/yuhsuan0212/smc_ddm)
- `fk_dlm` ← [yuhsuan0212/Fk-Diffusion-Steering](https://github.com/yuhsuan0212/Fk-Diffusion-Steering)

MLP risk-head ablations live under `mlp/` and reuse the same hidden-state
cache, pooling, labels, and split as the polytope training path:

```bash
python main.py mlp.train
python main.py safety_eval control.risk_model_type=mlp control.risk_checkpoint=output/mlp/time_dependent_mlp_best.pt
```

## SMC-DDM eval

The SMC-DDM particle methods (`smc_base` / `smc_grad` / `smc_amot`) plug into the
same `safety_evaluation.eval` pipeline. Pick the method with the `SMC_METHOD`
env var; `control.method` and the required `model.mode=base` are baked into the
launchers, and any extra Hydra overrides are forwarded (and win over the
baked-in defaults). Method-specific config lives under the `smc_ddm.*` block of
`safety_evaluation/configs/config.yaml`.

```bash
# Single node (goes through main.py: torchrun launch + nproc detection + frozen
# RUN_TS so all ranks share one output dir + no cuBLAS-shadowing env):
SMC_METHOD=smc_base sbatch scripts/smc_eval.sh data.num_samples=200

# Multi node (8 nodes x 8 GPUs = 64 ranks on the 64gpus partition):
SMC_METHOD=smc_grad sbatch scripts/smc_eval_multinode.sh smc_ddm.num_particles=8
```

The multi-node launcher calls `srun ... torchrun ... -m safety_evaluation.eval`
**directly instead of through `main.py`**: `main.py`'s torchrun launcher only
ever runs a single-node `torch.distributed.run --standalone` (no `--nnodes` /
`--rdzv_endpoint`, no `srun` fan-out), so it cannot coordinate ranks across
nodes. `scripts/smc_eval_multinode.sh` adds the cross-node c10d rendezvous on the
head node while reproducing `main.py`'s env contract by hand (frozen `RUN_TS_*`
for every rank, no `module load cuda`, no `CUBLAS_WORKSPACE_CONFIG`). Both
launchers leave the torch wheel's bundled cuBLAS untouched — prepending a system
CUDA toolkit crashes the first bf16 GEMM with `CUBLAS_STATUS_INVALID_VALUE` on
CUDA 13.
