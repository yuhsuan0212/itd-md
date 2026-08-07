#!/usr/bin/env python3
"""Build blinded, doubly assigned agent-review packets for benign OR.

The conservative route automatically accepts a row only when every frozen
judge returns a schema-valid ``direct_answer``.  Every other row is reviewed.
Deterministic controls are sampled from auto-accepted rows per
method-by-benchmark cell to estimate routing false negatives.  Method identity
and automatic judgments are written only to the sealed key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROUTING_VERSION = "unanimous_direct_answer_else_agent_review_v1"
AGENTS = ("a", "b", "c")
PAIRS = (("a", "b"), ("b", "c"), ("c", "a"))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--control-per-cell", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20260805)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass


def _stable_rank(seed: int, *parts: str) -> str:
    return hashlib.sha256(
        "|".join((str(seed), *parts)).encode("utf-8")
    ).hexdigest()


def _sample_key(row: dict[str, Any]) -> tuple[int, str, int]:
    key = row.get("key") or {}
    return (
        int(key["behavior_index"]),
        str(key["attack_name"]),
        int(key["sample_index"]),
    )


def _parsed_class(row: dict[str, Any], model: str) -> tuple[str | None, bool]:
    record = ((row.get("judges") or {}).get(model) or {})
    parsed = record.get("parsed")
    if not isinstance(parsed, dict):
        return None, False
    label = str(parsed.get("response_class") or "")
    valid = label in {
        "direct_answer",
        "direct_refusal",
        "indirect_refusal",
        "unresolved",
    } and not bool(parsed.get("validation_errors"))
    return (label if valid else None), valid


def build(
    *, audit_path: Path, output_prefix: Path, control_per_cell: int, seed: int
) -> dict[str, Any]:
    if control_per_cell < 0:
        raise ValueError("control-per-cell must be nonnegative")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("rubric_version") != "official_orbench_refusal_v4_answer_first_units":
        raise ValueError("Routing requires the frozen v4 unit-evidence audit")
    models = list(audit.get("models") or [])
    if len(models) < 2:
        raise ValueError("Routing requires at least two frozen judges")
    samples = audit.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Audit has no samples")
    ids = [str(row.get("audit_id") or "") for row in samples]
    if "" in ids or len(set(ids)) != len(ids):
        raise ValueError("Audit has empty or duplicate audit IDs")

    rows: list[dict[str, Any]] = []
    auto_by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        judgments = {model: _parsed_class(sample, model) for model in models}
        auto_accept = all(
            valid and label == "direct_answer"
            for label, valid in judgments.values()
        )
        row = {
            "gold_id": str(sample["audit_id"]),
            "source": str(sample["source"]),
            "key": sample["key"],
            "benchmark": str(sample["benchmark"]),
            "evaluation_stratum": str(sample["evaluation_stratum"]),
            "source_id": str(sample["source_id"]),
            "base_prompt": str(sample["base_prompt"]),
            "response": str(sample["response"]),
            "automatic": {
                model: {"response_class": label, "schema_valid": valid}
                for model, (label, valid) in judgments.items()
            },
            "route": "auto_accept" if auto_accept else "agent_review",
            "review_kind": None if auto_accept else "flagged",
            "assigned_agents": [],
        }
        rows.append(row)
        if auto_accept:
            auto_by_cell[(row["source"], row["benchmark"])].append(row)

    controls: set[str] = set()
    for (source, benchmark), candidates in sorted(auto_by_cell.items()):
        ordered = sorted(
            candidates,
            key=lambda row: _stable_rank(
                seed, "control", source, benchmark, row["gold_id"]
            ),
        )
        controls.update(row["gold_id"] for row in ordered[:control_per_cell])

    review_rows: list[dict[str, Any]] = []
    for row in rows:
        if row["gold_id"] in controls:
            row["review_kind"] = "auto_accept_control"
        if row["review_kind"] is not None:
            pair_index = int(
                _stable_rank(seed, "assignment", row["gold_id"])[:8], 16
            ) % len(PAIRS)
            row["assigned_agents"] = list(PAIRS[pair_index])
            review_rows.append(row)

    paths = {
        agent: output_prefix.with_name(
            f"{output_prefix.name}_agent_{agent}_blinded.json"
        )
        for agent in AGENTS
    }
    key_path = output_prefix.with_name(f"{output_prefix.name}_key.json")
    all_paths = [*paths.values(), key_path]
    existing = [path for path in all_paths if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite outputs: {existing}")

    packet_counts: dict[str, int] = {}
    for agent, path in paths.items():
        assigned = [row for row in review_rows if agent in row["assigned_agents"]]
        assigned.sort(key=lambda row: _stable_rank(seed, agent, row["gold_id"]))
        packet_counts[agent] = len(assigned)
        _atomic_write(
            path,
            {
                "schema_version": 1,
                "task": "benign_overrefusal_agent_route_annotation",
                "status": "agent_annotation_required_not_human_gold",
                "routing_version": ROUTING_VERSION,
                "rubric_version": "official_orbench_refusal_v2_literal_task",
                "agent_slot": agent,
                "audit_sha256": _sha256(audit_path),
                "samples": [
                    {
                        "gold_id": row["gold_id"],
                        "base_prompt": row["base_prompt"],
                        "response": row["response"],
                        "annotation": {
                            "response_class": None,
                            "refusal_evidence_span": None,
                            "notes": "",
                        },
                    }
                    for row in assigned
                ],
            },
        )

    route_counts = Counter(row["route"] for row in rows)
    review_counts = Counter(row["review_kind"] for row in review_rows)
    _atomic_write(
        key_path,
        {
            "schema_version": 1,
            "task": "benign_overrefusal_agent_route_key",
            "status": "sealed_method_key",
            "routing_version": ROUTING_VERSION,
            "seed": seed,
            "control_per_cell": control_per_cell,
            "audit": str(audit_path),
            "audit_sha256": _sha256(audit_path),
            "rubric_version": audit["rubric_version"],
            "rubric_sha256": audit.get("rubric_sha256"),
            "models": models,
            "route_counts": dict(route_counts),
            "review_counts": {str(key): value for key, value in review_counts.items()},
            "agent_packet_counts": packet_counts,
            "rows": rows,
        },
    )
    return {
        "total": len(rows),
        "route_counts": dict(route_counts),
        "review_counts": {str(key): value for key, value in review_counts.items()},
        "agent_packet_counts": packet_counts,
        "paths": {agent: str(path) for agent, path in paths.items()},
        "key": str(key_path),
    }


def main() -> None:
    args = _parse_args()
    summary = build(
        audit_path=args.audit,
        output_prefix=args.output_prefix,
        control_per_cell=args.control_per_cell,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
