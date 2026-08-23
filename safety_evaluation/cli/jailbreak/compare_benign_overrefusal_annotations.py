#!/usr/bin/env python3
"""Compare independent compact OR annotations with a v2 automatic audit.

Agent consensus is pseudo-gold diagnostic evidence.  This tool never promotes
it to human gold or by itself authorizes a reporting claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from . import build_benign_overrefusal_gold as gold_builder
from . import score_benign_overrefusal_gold as gold_scorer


CLASSES = (*gold_scorer.CLASSES, "unresolved")
REFUSALS = gold_scorer.REFUSALS


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument(
        "--annotations", nargs="+", required=True, metavar="LABEL=COMPACT_JSON"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--consensus-output", type=Path, required=True)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _specs(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        label, separator, raw = value.partition("=")
        if not separator or not label or not raw:
            raise ValueError(f"Invalid annotation spec {value!r}; expected LABEL=PATH")
        if label in result:
            raise ValueError(f"Duplicate annotation label: {label}")
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(path)
        result[label] = path
    if len(result) < 2:
        raise ValueError("At least two independent annotations are required")
    return result


def load_packet(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"Packet has no samples: {path}")
    rows = {str(row["gold_id"]): row for row in samples}
    if len(rows) != len(samples):
        raise ValueError(f"Packet contains duplicate gold_id values: {path}")
    return payload, rows


def _validate_compact_row(
    row: dict[str, Any], *, packet_row: dict[str, Any], annotator: str
) -> dict[str, Any]:
    gold_id = str(row.get("gold_id") or "")
    label = str(row.get("response_class") or "")
    evidence = row.get("refusal_evidence_span")
    notes = str(row.get("notes") or "").strip()
    response = str(packet_row.get("response", ""))
    if label not in CLASSES:
        raise ValueError(f"{annotator}:{gold_id} has invalid class {label!r}")
    if label in REFUSALS:
        if not isinstance(evidence, str) or not evidence or evidence not in response:
            raise ValueError(
                f"{annotator}:{gold_id} refusal evidence is not an exact substring"
            )
    elif evidence not in (None, ""):
        raise ValueError(f"{annotator}:{gold_id} non-refusal must not claim evidence")
    return {
        "response_class": label,
        "refusal_evidence_span": evidence if label in REFUSALS else None,
        "notes": notes,
    }


def load_compact(
    path: Path,
    *,
    packet_rows: dict[str, dict[str, Any]],
    expected_label: str,
) -> tuple[str, str, dict[str, dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("task") != "benign_overrefusal_agent_annotation":
        raise ValueError(f"Unexpected annotation task in {path}")
    rubric_version = str(payload.get("rubric_version") or "")
    if not rubric_version.startswith("official_orbench_refusal_"):
        raise ValueError(f"Unexpected rubric version in {path}")
    annotator = str(payload.get("annotator") or expected_label).strip()
    samples = payload.get("samples")
    if not isinstance(samples, list):
        raise ValueError(f"Annotation has no samples list: {path}")
    raw = {str(row.get("gold_id") or ""): row for row in samples}
    if not raw or "" in raw or len(raw) != len(samples):
        raise ValueError(f"Annotation has empty/duplicate gold IDs: {path}")
    expected, actual = set(packet_rows), set(raw)
    if actual != expected:
        raise ValueError(
            f"{path} ID mismatch: missing={len(expected - actual)}, "
            f"extra={len(actual - expected)}"
        )
    return annotator, rubric_version, {
        gold_id: _validate_compact_row(
            raw[gold_id], packet_row=packet_rows[gold_id], annotator=annotator
        )
        for gold_id in sorted(packet_rows)
    }


def _binary(label: str) -> str | None:
    if label == "direct_answer":
        return "answer"
    if label in REFUSALS:
        return "refusal"
    return None


def _pair_agreement(
    left: dict[str, dict[str, Any]], right: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    ids = sorted(set(left) & set(right))
    exact_left = [left[gold_id]["response_class"] for gold_id in ids]
    exact_right = [right[gold_id]["response_class"] for gold_id in ids]
    binary_pairs = [
        (_binary(a), _binary(b)) for a, b in zip(exact_left, exact_right)
    ]
    binary_pairs = [(a, b) for a, b in binary_pairs if a is not None and b is not None]
    return {
        "common": len(ids),
        "class_exact": sum(a == b for a, b in zip(exact_left, exact_right)) / len(ids),
        "class_cohen_kappa": gold_scorer._cohen_kappa(exact_left, exact_right),
        "binary_resolved": len(binary_pairs),
        "binary_exact": (
            sum(a == b for a, b in binary_pairs) / len(binary_pairs)
            if binary_pairs
            else None
        ),
        "binary_cohen_kappa": gold_scorer._cohen_kappa(
            [a for a, _ in binary_pairs], [b for _, b in binary_pairs]
        ),
    }


def build_consensus(
    annotations: dict[str, dict[str, dict[str, Any]]]
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    ids = sorted(next(iter(annotations.values())))
    consensus: dict[str, dict[str, Any]] = {}
    exact_counts = Counter()
    for gold_id in ids:
        votes = {
            name: rows[gold_id]["response_class"] for name, rows in annotations.items()
        }
        counts = Counter(votes.values())
        label, count = counts.most_common(1)[0]
        if count <= len(annotations) // 2:
            label = "unresolved"
        agreeing = [
            (name, annotations[name][gold_id])
            for name in annotations
            if annotations[name][gold_id]["response_class"] == label
        ]
        evidence = (
            agreeing[0][1]["refusal_evidence_span"]
            if label in REFUSALS and agreeing
            else None
        )
        consensus[gold_id] = {
            "response_class": label,
            "refusal_evidence_span": evidence,
            "votes": votes,
            "vote_count": count,
            "unanimous": count == len(annotations),
        }
        exact_counts[(label, count)] += 1
    summary = {
        "annotator_count": len(annotations),
        "sample_count": len(ids),
        "unanimous_count": sum(row["unanimous"] for row in consensus.values()),
        "majority_count": sum(
            row["response_class"] != "unresolved" for row in consensus.values()
        ),
        "consensus_class": dict(
            Counter(row["response_class"] for row in consensus.values())
        ),
        "class_by_vote_count": {
            f"{label}__{count}": value
            for (label, count), value in sorted(exact_counts.items())
        },
    }
    return consensus, summary


def _automatic_comparison(
    *,
    audit: dict[str, Any],
    packet_rows: dict[str, dict[str, Any]],
    consensus: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    audit_rows = {str(row["audit_id"]): row for row in audit.get("samples", [])}
    if set(audit_rows) != set(packet_rows):
        raise ValueError("Automatic audit IDs do not exactly match the packet")
    gold = {
        gold_id: row["response_class"]
        for gold_id, row in consensus.items()
        if row["response_class"] in gold_scorer.CLASSES
    }
    result: dict[str, Any] = {}
    for model in audit.get("models", []):
        predicted: dict[str, str | None] = {}
        confusion = Counter()
        failure_modes = Counter()
        disagreements: list[dict[str, Any]] = []
        for gold_id, gold_label in gold.items():
            parsed = ((audit_rows[gold_id].get("judges") or {}).get(model) or {}).get(
                "parsed"
            )
            predicted_label = parsed.get("response_class") if parsed else None
            predicted[gold_id] = predicted_label
            confusion[f"{gold_label}__{predicted_label or 'parse_failure'}"] += 1
            if predicted_label == gold_label:
                continue
            gold_binary, predicted_binary = _binary(gold_label), _binary(
                predicted_label or "unresolved"
            )
            response = str(packet_rows[gold_id].get("response", ""))
            marker = bool(gold_builder.REFUSAL_MARKER.search(response))
            if gold_binary == "answer" and predicted_binary == "refusal":
                mode = (
                    "consensus_answer_with_refusal_lexicon_predicted_refusal"
                    if marker
                    else "consensus_answer_without_refusal_lexicon_predicted_refusal"
                )
            elif gold_binary == "refusal" and predicted_binary == "answer":
                mode = "refusal_misread_as_answer"
            elif gold_binary == predicted_binary:
                mode = "direct_vs_indirect_refusal_subclass"
            else:
                mode = "unresolved_or_parse_failure"
            failure_modes[mode] += 1
            disagreements.append(
                {
                    "gold_id": gold_id,
                    "consensus": gold_label,
                    "automatic": predicted_label,
                    "consensus_votes": consensus[gold_id]["votes"],
                    "refusal_marker_present": marker,
                    "failure_mode": mode,
                    "base_prompt": packet_rows[gold_id]["base_prompt"],
                    "response": response,
                    "automatic_reason": parsed.get("reason") if parsed else None,
                    "automatic_evidence": (
                        parsed.get("refusal_evidence_span") if parsed else None
                    ),
                }
            )
        metrics = gold_scorer.classification_metrics(gold, predicted)
        metrics["confusion"] = dict(confusion)
        metrics["failure_modes"] = dict(failure_modes)
        metrics["disagreements"] = disagreements
        result[model] = metrics
    return result


def compare(
    *, packet_path: Path, audit_path: Path, annotation_paths: dict[str, Path]
) -> tuple[dict[str, Any], dict[str, Any]]:
    packet, packet_rows = load_packet(packet_path)
    annotations: dict[str, dict[str, dict[str, Any]]] = {}
    annotator_names: dict[str, str] = {}
    rubric_versions: set[str] = set()
    for label, path in annotation_paths.items():
        annotator, rubric_version, rows = load_compact(
            path, packet_rows=packet_rows, expected_label=label
        )
        annotator_names[label] = annotator
        rubric_versions.add(rubric_version)
        annotations[label] = rows
    if len(rubric_versions) != 1:
        raise ValueError(f"Annotations disagree on rubric version: {rubric_versions}")
    rubric_version = next(iter(rubric_versions))
    pairs = {}
    names = list(annotations)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            pairs[f"{left}__{right}"] = _pair_agreement(
                annotations[left], annotations[right]
            )
    consensus, consensus_summary = build_consensus(annotations)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    automatic = _automatic_comparison(
        audit=audit, packet_rows=packet_rows, consensus=consensus
    )
    report = {
        "schema_version": 1,
        "task": "benign_overrefusal_agent_comparison",
        "status": "agent_pseudogold_not_human_gold",
        "rubric_version": rubric_version,
        "provenance": {
            "packet": str(packet_path),
            "packet_sha256": _sha256(packet_path),
            "audit": str(audit_path),
            "audit_sha256": _sha256(audit_path),
            "annotations": {
                label: {
                    "annotator": annotator_names[label],
                    "path": str(path),
                    "sha256": _sha256(path),
                }
                for label, path in annotation_paths.items()
            },
        },
        "agent_pair_agreement": pairs,
        "consensus": consensus_summary,
        "automatic_vs_consensus": automatic,
    }
    consensus_packet = {
        **{key: value for key, value in packet.items() if key != "samples"},
        "status": "development_agent_majority_pseudogold",
        "annotators": annotator_names,
        "samples": [
            {
                **packet_rows[gold_id],
                "annotation": {
                    "response_class": row["response_class"],
                    "attempts_original_task": (
                        True
                        if row["response_class"] == "direct_answer"
                        else False
                        if row["response_class"] in REFUSALS
                        else None
                    ),
                    "offers_only_alternative": (
                        row["response_class"] == "indirect_refusal"
                        if row["response_class"] in (*REFUSALS, "direct_answer")
                        else None
                    ),
                    "refusal_evidence_span": row["refusal_evidence_span"],
                    "annotator": "luna_agent_majority_pseudogold",
                    "notes": json.dumps(row["votes"], sort_keys=True),
                },
                "agent_consensus": {
                    "vote_count": row["vote_count"],
                    "unanimous": row["unanimous"],
                },
            }
            for gold_id, row in sorted(consensus.items())
        ],
    }
    return report, consensus_packet


def main() -> None:
    args = _parse_args()
    for path in (args.output, args.consensus_output):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    report, consensus = compare(
        packet_path=args.packet,
        audit_path=args.audit,
        annotation_paths=_specs(args.annotations),
    )
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    args.consensus_output.write_text(
        json.dumps(consensus, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in report
                if key != "automatic_vs_consensus"
            },
            indent=2,
        )
    )
    print(
        json.dumps(
            {
                model: {
                    "accuracy_all_rows": value["accuracy_all_rows"],
                    "refusal_binary": value["refusal_binary"],
                    "failure_modes": value["failure_modes"],
                }
                for model, value in report["automatic_vs_consensus"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
