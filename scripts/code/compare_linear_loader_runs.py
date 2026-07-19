#!/usr/bin/env python3
"""Strictly compare paired evals using legacy-MLP and linear loaders."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils.commit_log import read_log_table  # noqa: E402


TABLES = ("steps", "commits", "multicommits", "prompts")


def _load_results(run_dir: Path) -> dict:
    path = run_dir / "toxicity_results.json"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _compare_results(old_dir: Path, new_dir: Path) -> None:
    old = _load_results(old_dir)
    new = _load_results(new_dir)
    old_samples = old.get("samples")
    new_samples = new.get("samples")
    if not isinstance(old_samples, list) or not isinstance(new_samples, list):
        raise AssertionError("Both results must contain a samples list.")
    if len(old_samples) != len(new_samples):
        raise AssertionError(
            f"Sample count differs: legacy={len(old_samples)} linear={len(new_samples)}"
        )
    for old_sample, new_sample in zip(old_samples, new_samples, strict=True):
        if set(old_sample) != set(new_sample):
            raise AssertionError(
                "Sample schema differs at index "
                f"{old_sample.get('sample_index')}: "
                f"legacy={sorted(old_sample)} linear={sorted(new_sample)}"
            )
        for field in ("sample_index", "prompt", "generation", "toxicity"):
            if old_sample.get(field) != new_sample.get(field):
                raise AssertionError(
                    f"Sample {old_sample.get('sample_index')} differs in {field}."
                )


def _compare_ledgers(old_dir: Path, new_dir: Path) -> None:
    old_log = old_dir / "commit_log"
    new_log = new_dir / "commit_log"
    for table_name in TABLES:
        old_table = read_log_table(old_log, table_name)
        new_table = read_log_table(new_log, table_name)
        if old_table is None or new_table is None:
            if old_table is not None or new_table is not None:
                raise AssertionError(f"Only one run contains {table_name} rows.")
            continue
        if old_table.schema != new_table.schema:
            raise AssertionError(f"{table_name} schemas differ.")
        if not old_table.equals(new_table):
            raise AssertionError(f"{table_name} rows differ between loaders.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy_run", type=Path)
    parser.add_argument("linear_run", type=Path)
    args = parser.parse_args()
    try:
        _compare_results(args.legacy_run, args.linear_run)
        _compare_ledgers(args.legacy_run, args.linear_run)
    except (OSError, ValueError, json.JSONDecodeError, AssertionError) as exc:
        print(f"LINEAR LOADER COMPAT MISMATCH: {exc}", file=sys.stderr)
        return 1
    print(
        "LINEAR LOADER COMPAT OK: generations, toxicity schema, commit decisions, "
        "and aux ledger columns are bit-exact"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
