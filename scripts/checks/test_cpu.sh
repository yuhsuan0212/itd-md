#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

if [[ -z "${MPLCONFIGDIR:-}" ]]; then
    TEST_MPL_CONFIG="$(mktemp -d)"
    trap 'rm -rf -- "${TEST_MPL_CONFIG}"' EXIT
    export MPLCONFIGDIR="${TEST_MPL_CONFIG}"
fi

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PYTHON="${PYTHON_BIN}"
elif [[ -x "${PROJECT_DIR}/.venv/bin/python" ]]; then
    PYTHON="${PROJECT_DIR}/.venv/bin/python"
else
    PYTHON="python"
fi

for test_file in tests/cpu/test_*_cpu.py; do
    "${PYTHON}" "${test_file}"
done
