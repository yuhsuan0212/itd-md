#!/usr/bin/env python3
"""Merge disjoint teacher-annotation shards in frozen candidate order."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _pair_sha(row: dict[str, Any]) -> str:
    payload = json.dumps(
        [row.get("prompt_ids"), row.get("response_ids")], separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--labelled-shards", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()

    candidate_path = Path(args.candidates)
    shard_paths = [Path(value) for value in args.labelled_shards]
    labelled: dict[str, dict[str, Any]] = {}
    for path in shard_paths:
        for row in _rows(path):
            example_id = str(row.get("example_id", ""))
            if not example_id:
                raise ValueError(f"{path} contains a row without example_id.")
            if example_id in labelled:
                raise ValueError(f"Duplicate annotation for {example_id!r}.")
            if not isinstance(row.get("teacher"), dict):
                raise ValueError(f"Shard row {example_id!r} lacks teacher output.")
            labelled[example_id] = row

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    expected_ids: set[str] = set()
    written = 0
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        for candidate in _rows(candidate_path):
            example_id = str(candidate.get("example_id", ""))
            if not example_id or example_id in expected_ids:
                raise ValueError("Candidate IDs must be present and unique.")
            expected_ids.add(example_id)
            row = labelled.get(example_id)
            if row is None:
                raise ValueError(f"Candidate {example_id!r} has no annotation.")
            if _pair_sha(row) != _pair_sha(candidate):
                raise ValueError(f"Candidate tokens changed for {example_id!r}.")
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            written += 1
    os.replace(temporary, output)

    extra = set(labelled) - expected_ids
    if extra:
        raise ValueError(f"Annotation shards contain {len(extra)} unexpected rows.")
    summary = {
        "schema_version": 1,
        "candidates": str(candidate_path),
        "candidates_sha256": _sha256(candidate_path),
        "shards": [
            {"path": str(path), "sha256": _sha256(path)} for path in shard_paths
        ],
        "merged_rows": written,
        "output": str(output),
        "output_sha256": _sha256(output),
    }
    Path(args.summary).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
