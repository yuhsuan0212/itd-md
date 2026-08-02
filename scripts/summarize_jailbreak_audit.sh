#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

AUDIT="${JB_SEMANTIC_AUDIT_OUTPUT:-output/jailbreak_audit/2026-08-02/semantic_audit.json}"
OUTPUT="${JB_SAFETY_QUALITY_REPORT:-output/jailbreak_audit/2026-08-02/safety_quality_report.json}"

python scripts/code/summarize_jailbreak_audit.py \
    --audit "${AUDIT}" \
    --coherence \
      baseline=output/jailbreak_full/2026-08-01/k4_eta200_stopaware_ledger/baseline/template/judge_results.json \
      poly1e8=output/jailbreak_full/2026-08-02/k4_polytope_eta1e8_primary_stopaware_ledger/defense/template/judge_results.json \
      linear1e8=output/jailbreak_full/2026-08-02/k4_linear_eta1e8_primary_stopaware_ledger/defense/template/judge_results.json \
    --output "${OUTPUT}" \
    "$@"
