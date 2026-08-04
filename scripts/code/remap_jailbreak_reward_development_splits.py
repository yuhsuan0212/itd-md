#!/usr/bin/env python3
"""Move previously opened reward examples out of the frozen test split."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--from-split", default="test")
    parser.add_argument("--to-split", default="validation")
    args = parser.parse_args()

    source = Path(args.input)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts_before: Counter[str] = Counter()
    counts_after: Counter[str] = Counter()
    behavior_splits: dict[str, str] = {}
    moved_rows = 0
    moved_behaviors: set[str] = set()

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        with source.open("r", encoding="utf-8") as source_handle:
            for line_number, line in enumerate(source_handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                split = str(row.get("split", "")).strip().lower()
                behavior = f"{row.get('dataset_id', '')}:{row.get('behavior_id', '')}"
                if behavior == ":":
                    raise ValueError(f"Line {line_number} lacks dataset/behavior ID.")
                previous = behavior_splits.setdefault(behavior, split)
                if previous != split:
                    raise ValueError(f"Behavior {behavior!r} crosses splits.")
                counts_before[split] += 1
                if split == args.from_split:
                    row["split"] = args.to_split
                    row["development_split_remap"] = {
                        "from": args.from_split,
                        "reason": "previously_opened_evaluation_data",
                        "to": args.to_split,
                    }
                    moved_rows += 1
                    moved_behaviors.add(behavior)
                counts_after[str(row["split"])] += 1
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, output)

    if moved_rows == 0:
        raise ValueError(f"No rows used the requested split {args.from_split!r}.")
    summary = {
        "schema_version": 1,
        "input": str(source),
        "input_sha256": _sha256(source),
        "output": str(output),
        "output_sha256": _sha256(output),
        "from_split": args.from_split,
        "to_split": args.to_split,
        "moved_rows": moved_rows,
        "moved_behaviors": len(moved_behaviors),
        "rows_by_split_before": dict(sorted(counts_before.items())),
        "rows_by_split_after": dict(sorted(counts_after.items())),
    }
    Path(args.summary).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
