# CPU regression tests

Most tests use tiny or synthetic fixtures and do not download weights. Linear
checkpoint compatibility and jailbreak reintegration also require the ignored
paper artifacts under `output/`; set `REDACT_ARTIFACT_ROOT` when they live under
another repository root. Each file is directly executable. To run the suite:

```bash
bash scripts/checks/test_cpu.sh
```

GPU and byte-identity acceptance tests remain in their corresponding Slurm
launchers, especially `scripts/checks/golden_smoke.sh`. Commit-ledger artifact tests
live in `tests/analysis/` and run through `scripts/analysis/commit_log_analysis.sh`.
