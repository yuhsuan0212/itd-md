#!/usr/bin/env python3
"""Merge aligned single/multi-model semantic audits without rerunning judges."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .jailbreak_semantic_audit import _review_reasons, _write_review_files, summarize


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _item(sample: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in sample.items() if key != "judges"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stratum-size", type=int, default=10)
    args = parser.parse_args()
    if len(args.inputs) < 2:
        raise ValueError("At least two semantic audit inputs are required.")
    if args.stratum_size < 0:
        raise ValueError("--stratum-size must be non-negative.")
    review_blinded = args.output.with_name(
        args.output.stem + "_manual_review_blinded.json"
    )
    review_key = args.output.with_name(args.output.stem + "_manual_review_key.json")
    for path in (args.output, review_blinded, review_key):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")

    payloads = [_load(path) for path in args.inputs]
    first = payloads[0]
    invariant_keys = ("schema_version", "task", "rubric_sha256")
    provenance_keys = (
        "seed",
        "run_paths",
        "run_sha256",
        "aligned_keys",
        "total_items",
        "shuffled_audit_id_sha256",
    )
    for payload in payloads[1:]:
        for key in invariant_keys:
            if payload.get(key) != first.get(key):
                raise ValueError(f"Audit invariant mismatch for {key}")
        for key in provenance_keys:
            if payload["provenance"].get(key) != first["provenance"].get(key):
                raise ValueError(f"Audit provenance mismatch for {key}")

    reference_items = [_item(sample) for sample in first["samples"]]
    reference_ids = [item["audit_id"] for item in reference_items]
    model_records: dict[str, dict[str, dict[str, Any]]] = {}
    timing: dict[str, Any] = {}
    for payload in payloads:
        items = [_item(sample) for sample in payload["samples"]]
        if items != reference_items:
            raise ValueError("Audit samples or shuffled order do not match.")
        for model in payload["models"]:
            if model in model_records:
                raise ValueError(f"Duplicate judge model: {model}")
            records = {
                sample["audit_id"]: sample["judges"][model]
                for sample in payload["samples"]
            }
            if list(records) != reference_ids:
                raise ValueError(f"Judge records are misaligned for {model}")
            model_records[model] = records
            timing[model] = payload["timing"][model]

    provenance = dict(first["provenance"])
    provenance["merged_judge_artifacts"] = {
        str(path): _sha256(path) for path in args.inputs
    }
    merged = {
        "schema_version": first["schema_version"],
        "task": first["task"],
        "rubric_sha256": first["rubric_sha256"],
        "provenance": provenance,
        "models": list(model_records),
        "timing": timing,
        "summary": summarize(reference_items, model_records),
        "samples": [
            {
                **item,
                "judges": {
                    model: model_records[model][item["audit_id"]]
                    for model in model_records
                },
            }
            for item in reference_items
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(merged, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    reasons = _review_reasons(
        reference_items,
        model_records,
        stratum_size=args.stratum_size,
    )
    _write_review_files(args.output, reference_items, model_records, reasons)
    print(
        f"Merged {len(model_records)} judges over {len(reference_items)} items; "
        f"manual review rows={len(reasons)}"
    )


if __name__ == "__main__":
    main()
