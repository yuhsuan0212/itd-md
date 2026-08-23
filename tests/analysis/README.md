# Artifact-backed analysis tests

These checks validate generated paper artifacts and therefore require the
corresponding ignored `output/` directories. Run them through the owning
analysis launcher; for example:

```bash
sbatch scripts/analysis/commit_log_analysis.sh
```
