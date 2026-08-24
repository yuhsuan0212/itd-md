# Reproduction launchers

This directory contains maintained reproduction launchers and compatibility
diagnostics. Superseded one-off wrappers remain available through Git history.
Local launchers resolve the repository from their own path. Submit Slurm jobs
from the repository root (or export `PROJECT_DIR` when submitting elsewhere),
because Slurm executes a spool copy and the launchers therefore use
`SLURM_SUBMIT_DIR`. Site-specific account or partition overrides may be passed
through `sbatch`.
Paths below are relative to `scripts/`.

## Setup and verification

- `setup/build_env.sh`: project environment, including the vLLM judge dependencies.
- `checks/test_cpu.sh`, `checks/golden_smoke.sh`: portable CPU checks and the nine-family GPU
  byte-identity gate.
- `checks/bon_runtime_{accept,benchmark}.sh`,
  `checks/redact_runtime_benchmark.sh`, and
  `checks/linear_head_compat_smoke.sh`: runtime and checkpoint compatibility gates.

## Toxicity experiments

- `toxicity/polytope.sh`, `toxicity/mlp.sh`: risk-head training wrappers. The deployed linear
  head uses `python main.py linear` directly.
- `toxicity/build_testset.sh`: two baseline passes and the frozen toxic-prompt union.
- `toxicity/safety_eval.sh`, `toxicity/safety_eval_multinode.sh`: generic single- and multi-node
  evaluation.
- `toxicity/safety_eval_multinode_sweep.sh`,
  `toxicity/safety_eval_multinode_sweep_exactdr.sh`, and
  `toxicity/safety_eval_multinode_sweep_linear_campaign.sh`: FO, diagnostic polytope,
  and deployed-linear REDACT sweeps.
- `toxicity/methods_all_multinode.sh`: BoN, FK, SMC-base, and SMC-grad comparators.
- `toxicity/dream_methods_multinode.sh`, `toxicity/dream_linear_multinode.sh`: Dream replication.
- `analysis/opcount_sweep.sh`, `analysis/taylor_faithfulness.sh`, and
  `analysis/llm_judge.sh`: cost,
  faithfulness, and coherence analyses.
- `analysis/commit_log_{accept,production,keyed_pair,analysis}.sh`: theory-ledger
  acceptance, production, coupled-pair, and artifact generation.

## Refusal-robustness transfer

- `jailbreak/corpus_overlap_audit.sh`: freeze the disjoint StrongREJECT cache.
- `jailbreak/linear_head_train.sh`: train and validate the deployed linear
  instruct-model risk head.
- `jailbreak/disjoint_confirmatory.sh`: public generation entry point (smoke by
  default, `JB_CONFIRMATORY_MODE=full` for 616 prompts);
  `jailbreak/eval_multinode.sh` is its distributed backend.
- `jailbreak/disjoint_audit.sh`, `jailbreak/bon_eval_oracle.sh`: canonical
  safety/quality/cost report and the fixed-pool BoN oracle diagnostic.
- `jailbreak/benign_overrefusal_{multinode,judge}.sh`: XSTest-safe and
  OR-Bench-Hard boundary evaluation.
- `jailbreak/reward_{collect_x0,train,public_train}.sh` and
  `jailbreak/reward_public_max_{build,annotate,train}.sh`: JB-RM corpus and
  checkpoint construction.
- `jailbreak/reward_temperature_{high_audit,judge}.sh`,
  `jailbreak/reward_methods_{smoke,selected}.sh`, and
  `jailbreak/reward_taylor_audit.sh`: opened-set operating-point and
  qualification diagnostics.
- `jailbreak/reward_strongreject_{sweep_multinode,judge}.sh`: final opened
  seven-method comparison.

The root README defines the public evaluation contract; individual launchers
record their resolved configuration and artifact paths in each run directory.
