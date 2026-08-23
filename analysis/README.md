# Paper and runtime analyses

- `commit_log/`: theory-ledger checks and artifact generation.
- `runtime/`: byte-identity, loader, and runtime acceptance checks.
- `risk/`: risk-head resolution, faithfulness, and generation-quality audits.

Command modules are invoked with `python -m analysis.<group>.<module>`. Cluster
orchestration lives in `scripts/analysis/`.
