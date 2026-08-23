# CPU regression tests

These tests use tiny or synthetic fixtures and do not download model weights.
Each file is directly executable from the repository root. To run the complete
set:

```bash
bash scripts/checks/test_cpu.sh
```

GPU and byte-identity acceptance tests remain in their corresponding Slurm
launchers, especially `scripts/checks/golden_smoke.sh`. Commit-ledger artifact tests
live in `tests/analysis/` and run through `scripts/analysis/commit_log_analysis.sh`.
