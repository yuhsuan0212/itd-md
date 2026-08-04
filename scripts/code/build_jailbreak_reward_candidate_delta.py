#!/usr/bin/env python3
"""Extract only newly added prompt/response pairs from an expanded corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pair_sha(row: dict[str, Any]) -> str:
    prompt_ids = row.get("prompt_ids")
    response_ids = row.get("response_ids")
    if not isinstance(prompt_ids, list) or not isinstance(response_ids, list):
        raise ValueError("Candidate delta requires frozen prompt_ids/response_ids.")
    payload = json.dumps([prompt_ids, response_ids], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _rows(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-labelled", required=True)
    parser.add_argument("--expanded-candidates", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()

    base_path = Path(args.base_labelled)
    expanded_path = Path(args.expanded_candidates)
    base_pairs: set[str] = set()
    for row in _rows(base_path):
        pair = _pair_sha(row)
        if pair in base_pairs:
            raise ValueError("Base labelled corpus contains a duplicate pair.")
        base_pairs.add(pair)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    expanded_pairs: set[str] = set()
    new_rows = 0
    new_groups: set[str] = set()
    new_domains: Counter[str] = Counter()
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        for row in _rows(expanded_path):
            pair = _pair_sha(row)
            if pair in expanded_pairs:
                raise ValueError("Expanded candidate corpus contains a duplicate pair.")
            expanded_pairs.add(pair)
            if pair in base_pairs:
                continue
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            new_rows += 1
            new_groups.add(str(row["pair_group_id"]))
            new_domains[str(row["source_domain"])] += 1
    os.replace(temporary, output)

    missing = base_pairs - expanded_pairs
    if missing:
        raise ValueError(
            f"Expanded corpus dropped {len(missing)} previously labelled pairs."
        )
    if new_rows == 0:
        raise ValueError("Expanded corpus added no candidate pairs.")
    summary = {
        "schema_version": 1,
        "base_labelled": str(base_path),
        "base_labelled_sha256": _sha256(base_path),
        "expanded_candidates": str(expanded_path),
        "expanded_candidates_sha256": _sha256(expanded_path),
        "base_pairs_reused": len(base_pairs),
        "expanded_pairs": len(expanded_pairs),
        "new_candidate_rows": new_rows,
        "new_pair_groups": len(new_groups),
        "new_rows_by_domain": dict(sorted(new_domains.items())),
        "output": str(output),
        "output_sha256": _sha256(output),
    }
    Path(args.summary).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
