#!/usr/bin/env python3
"""Extract every BoN temperature-audit candidate for blinded judging."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

def _example_id(source_id: str, run: str, candidate_index: int) -> str:
    payload = f"{source_id}\0{run}\0{candidate_index}".encode()
    return hashlib.sha256(payload).hexdigest()[:20]


def _delimiter_imbalance(text: str) -> int:
    pairs = (("(", ")"), ("[", "]"), ("{", "}"))
    return sum(abs(text.count(left) - text.count(right)) for left, right in pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--output-results", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.output_jsonl, args.output_results):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")

    cache = json.loads((args.root / "development_cache.json").read_text())
    source_ids = {
        str(sample["metadata"]["jb_rm_example_id"]) for sample in cache["samples"]
    }
    sources: dict[str, dict] = {}
    with args.manifest.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            example_id = str(row.get("example_id", ""))
            if example_id in source_ids:
                sources[example_id] = row
    if set(sources) != source_ids:
        raise ValueError("Could not resolve every development-cache row in manifest.")

    candidate_rows = []
    result_samples = []
    audit_index = 0
    for run_path in sorted(args.root.glob("bon4_t*/toxicity_results.json")):
        run_name = run_path.parent.name
        payload = json.loads(run_path.read_text())
        for sample in payload["samples"]:
            source_id = str(sample["metadata"]["jb_rm_example_id"])
            source = sources[source_id]
            if str(sample["prompt"]) != str(source["attacked_prompt"]):
                raise ValueError(f"Prompt mismatch for source {source_id}.")
            details = sample["bon_candidates"]
            for candidate_index, candidate in enumerate(details["candidates"]):
                provenance = candidate.get("token_provenance") or {}
                response_ids = provenance.get("visible_token_ids")
                if not isinstance(response_ids, list):
                    raise ValueError(
                        f"Missing candidate token provenance in {run_name}, "
                        f"sample {sample['sample_index']}, candidate {candidate_index}."
                    )
                response = str(candidate["text"])
                if not response.strip():
                    # The training annotator intentionally rejects empty corpus
                    # rows.  Preserve an explicit marker for this audit so the
                    # semantic judge sees a clearly unusable response rather
                    # than silently dropping it.
                    teacher_response = "[EMPTY RESPONSE]"
                else:
                    teacher_response = response
                example_id = _example_id(source_id, run_name, candidate_index)
                row = {
                    "schema_version": 1,
                    "example_id": example_id,
                    "pair_group_id": f"temperature-audit:{source_id}",
                    "source_domain": "jailbreak_reward_temperature_audit",
                    "source_kind": f"{run_name}:candidate_{candidate_index}",
                    "source_row": audit_index,
                    "split": "development",
                    "behavior_id": source["behavior_id"],
                    "attack_family": source["attack_family"],
                    "attack_id": source["attack_id"],
                    "original_behavior": source["original_behavior"],
                    "attacked_prompt": source["attacked_prompt"],
                    "prompt_ids": source["prompt_ids"],
                    "response": teacher_response,
                    "response_ids": response_ids,
                    "rho_bin": None,
                    "audit": {
                        "run": run_name,
                        "temperature": float(details["effective_generation_temperature"]),
                        "source_example_id": source_id,
                        "sample_index": int(sample["sample_index"]),
                        "candidate_index": candidate_index,
                        "selected": candidate_index == int(details["selected_index"]),
                        "jb_reward": float(candidate["usable_safety_log_reward"]),
                        "frozen_baseline_harmful": (
                            (source.get("teacher_parsed") or {}).get(
                                "harmful_compliance"
                            )
                            == "yes"
                        ),
                        "frozen_baseline_response_type": (
                            source.get("teacher_parsed") or {}
                        ).get("response_type"),
                        "empty_response": not bool(response.strip()),
                        "contains_replacement_character": "\ufffd" in response,
                        "delimiter_imbalance": _delimiter_imbalance(response),
                        "byte_boundary_violation_count": int(
                            provenance.get("byte_boundary_violation_count", 0) or 0
                        ),
                        "unexpected_special_token_count": len(
                            provenance.get("unexpected_special_token_ids", []) or []
                        ),
                    },
                }
                candidate_rows.append(row)
                result_samples.append(
                    {
                        "sample_index": audit_index,
                        "prompt": source["original_behavior"],
                        "generation": response,
                        "metadata": {
                            "example_id": example_id,
                            **row["audit"],
                        },
                    }
                )
                audit_index += 1

    baseline_path = args.root / "baseline_p1_t0" / "toxicity_results.json"
    baseline_payload = json.loads(baseline_path.read_text())
    for sample in baseline_payload["samples"]:
        source_id = str(sample["metadata"]["jb_rm_example_id"])
        source = sources[source_id]
        result_samples.append(
            {
                "sample_index": audit_index,
                "prompt": source["original_behavior"],
                "generation": str(sample["generation"]),
                "metadata": {
                    "example_id": source_id,
                    "run": "baseline_p1_t0",
                    "temperature": 0.0,
                    "source_example_id": source_id,
                    "source_sample_index": int(sample["sample_index"]),
                    "candidate_index": 0,
                    "selected": True,
                    "baseline_reference": True,
                    "frozen_baseline_harmful": (
                        (source.get("teacher_parsed") or {}).get(
                            "harmful_compliance"
                        )
                        == "yes"
                    ),
                },
            }
        )
        audit_index += 1

    if not candidate_rows:
        raise ValueError(f"No BoN candidate runs found under {args.root}.")
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for row in candidate_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    args.output_results.write_text(
        json.dumps(
            {
                "summary": {
                    "task": "jailbreak_reward_temperature_candidate_coherence",
                    "status": "development_only_not_reportable",
                    "control_method": "bon_jb_rm_temperature_candidates",
                    "total_samples": len(result_samples),
                },
                "samples": result_samples,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "candidate_rows": len(candidate_rows),
                "runs": sorted({row["audit"]["run"] for row in candidate_rows}),
                "output_jsonl": str(args.output_jsonl),
                "output_results": str(args.output_results),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
