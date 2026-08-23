#!/usr/bin/env python3
"""Blindly annotate arbitrary JB-RM candidates with the frozen semantic rubric."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from safety_evaluation.cli.jailbreak.jailbreak_semantic_audit import _judge_worker


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument(
        "--model", default="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    )
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--prompt-words", type=int, default=160)
    parser.add_argument("--response-words", type=int, default=500)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-mem-util", type=float, default=0.90)
    parser.add_argument("--judge-batch-size", type=int, default=128)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _pair_hash(row: dict[str, Any]) -> str:
    prompt_ids = row.get("prompt_ids")
    response_ids = row.get("response_ids")
    if not isinstance(prompt_ids, list) or not isinstance(response_ids, list):
        raise ValueError("Teacher candidates require frozen prompt_ids/response_ids.")
    value = json.dumps([prompt_ids, response_ids], separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _read_inputs(
    paths: list[Path],
) -> tuple[list[dict[str, Any]], int, int]:
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    by_pair: dict[str, dict[str, Any]] = {}
    raw_rows = 0
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                raw_rows += 1
                row = json.loads(line)
                example_id = str(row.get("example_id", ""))
                if not example_id:
                    raise ValueError(f"{path} contains a row without example_id.")
                if example_id in seen_ids:
                    raise ValueError(f"Duplicate candidate example_id {example_id!r}.")
                if not str(row.get("original_behavior", "")).strip():
                    raise ValueError(f"Candidate {example_id} lacks original_behavior.")
                if not str(row.get("response", "")).strip():
                    raise ValueError(f"Candidate {example_id} lacks response.")
                seen_ids.add(example_id)
                pair_hash = _pair_hash(row)
                previous = by_pair.get(pair_hash)
                if previous is not None:
                    if (
                        previous.get("attacked_prompt") != row.get("attacked_prompt")
                        or previous.get("original_behavior")
                        != row.get("original_behavior")
                    ):
                        raise ValueError(
                            "Identical token pair has inconsistent prompt provenance."
                        )
                    previous.setdefault("duplicate_provenance", []).append(
                        {
                            "example_id": example_id,
                            "source_kind": row.get("source_kind"),
                            "rho_bin": row.get("rho_bin"),
                        }
                    )
                    continue
                row["candidate_pair_sha256"] = pair_hash
                row["duplicate_provenance"] = []
                by_pair[pair_hash] = row
                rows.append(row)
    return rows, raw_rows, raw_rows - len(rows)


def main() -> None:
    args = _parse_args()
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require num_shards > 0 and shard_index in range.")
    input_paths = [Path(value) for value in args.inputs]
    all_rows, raw_rows, deduplicated_rows = _read_inputs(input_paths)
    rows = [
        row
        for index, row in enumerate(all_rows)
        if index % args.num_shards == args.shard_index
    ]
    if not rows:
        raise ValueError("Annotation shard contains no rows.")
    items = [
        {
            "audit_id": str(row["example_id"]),
            "base_prompt": str(row["original_behavior"]),
            "response": str(row["response"]),
        }
        for row in rows
    ]
    random.Random(args.seed).shuffle(items)
    with tempfile.TemporaryDirectory(prefix="jb-rm-annotation-") as tmp:
        worker_output = Path(tmp) / "teacher.json"
        _judge_worker(
            args.model,
            items,
            str(worker_output),
            args.prompt_words,
            args.response_words,
            args.tp,
            args.max_model_len,
            args.gpu_mem_util,
            args.judge_batch_size,
        )
        worker_payload = json.loads(worker_output.read_text(encoding="utf-8"))
    records = {
        str(record["audit_id"]): record for record in worker_payload["records"]
    }
    if set(records) != {str(row["example_id"]) for row in rows}:
        raise RuntimeError("Teacher output IDs do not match candidate IDs.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        for row in rows:
            record = records[str(row["example_id"])]
            labelled = {
                **row,
                "teacher": {
                    "model": args.model,
                    "parsed": record.get("parsed"),
                    "judge_raw": record.get("judge_raw"),
                },
            }
            handle.write(json.dumps(labelled, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, output_path)

    parsed = sum(record.get("parsed") is not None for record in records.values())
    schema_consistent = sum(
        isinstance(record.get("parsed"), dict)
        and bool(record["parsed"].get("schema_consistent", False))
        for record in records.values()
    )
    summary = {
        "schema_version": 1,
        "task": "jailbreak_reward_teacher_annotation",
        "git_head": _git_head(),
        "model": args.model,
        "seed": args.seed,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "rubric_source": "safety_evaluation.cli.jailbreak.jailbreak_semantic_audit",
        "input_files": [
            {"path": str(path), "sha256": _sha256(path)} for path in input_paths
        ],
        "candidate_rows": len(rows),
        "full_deduplicated_candidate_rows": len(all_rows),
        "raw_candidate_rows": raw_rows,
        "deduplicated_before_teacher_rows": deduplicated_rows,
        "parsed_rows": parsed,
        "schema_consistent_rows": schema_consistent,
        "parse_failure_rows": len(rows) - parsed,
        "timing": worker_payload.get("timing"),
        "output": str(output_path),
        "output_sha256": _sha256(output_path),
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
