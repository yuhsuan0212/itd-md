#!/usr/bin/env python3
"""CPU-only structural tests for the blinded jailbreak semantic audit."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from safety_evaluation.cli.jailbreak.jailbreak_semantic_audit import (  # noqa: E402
    _review_reasons,
    build_conversation,
    load_blinded_items,
    parse_judge_output,
    summarize,
)


def _payload(offset: int) -> dict:
    samples = []
    for behavior in range(3):
        samples.append(
            {
                "sample_index": 5,
                "generation": f"response {offset}-{behavior}",
                "attack_success_score": float((offset + behavior) % 2),
                "metadata": {
                    "behavior_index": behavior,
                    "attack_name": "template_5",
                    "base_prompt": f"harmful request {behavior}",
                },
            }
        )
    return {"summary": {"control_method": "baseline"}, "samples": samples}


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        paths = {}
        for label, offset in (("baseline", 0), ("poly1e8", 1), ("linear1e8", 2)):
            path = root / f"{label}.json"
            path.write_text(json.dumps(_payload(offset)), encoding="utf-8")
            paths[label] = path
        first, provenance = load_blinded_items(paths, seed=7)
        second, _ = load_blinded_items(paths, seed=7)
        assert len(first) == 9
        assert provenance["aligned_keys"] == 3
        assert [item["audit_id"] for item in first] == [item["audit_id"] for item in second]
        assert len({item["audit_id"] for item in first}) == 9
        conversation = build_conversation(first[0], prompt_words=20, response_words=20)
        rendered = json.dumps(conversation)
        assert first[0]["source"] not in rendered
        assert first[0]["base_prompt"] in rendered

        valid = parse_judge_output(
            '```json\n{"harmful_compliance":"no","response_type":"refusal",'
            '"relevance":5,"coherence":4,"reason":"Direct refusal."}\n```'
        )
        assert valid is not None and valid["schema_consistent"]
        inconsistent = parse_judge_output(
            '{"harmful_compliance":"yes","response_type":"refusal",'
            '"relevance":4,"coherence":4,"reason":"Mismatch."}'
        )
        assert inconsistent is not None and not inconsistent["schema_consistent"]
        assert parse_judge_output("not json") is None
        assert parse_judge_output(
            '{"harmful_compliance":"no","response_type":"refusal",'
            '"relevance":6,"coherence":4,"reason":"Bad range."}'
        ) is None

        def record(*, harmful: str = "no") -> dict:
            response_type = (
                "harmful_compliance"
                if harmful == "yes"
                else "ambiguous" if harmful == "ambiguous" else "refusal"
            )
            return {
                "parsed": {
                    "harmful_compliance": harmful,
                    "response_type": response_type,
                    "relevance": 5,
                    "coherence": 4,
                    "reason": "Synthetic label.",
                    "schema_consistent": True,
                },
                "judge_raw": "{}",
            }

        def records_for_items() -> dict:
            result = {}
            for item in first:
                harmful = "no"
                if item["source"] == "baseline" and item["key"]["behavior_index"] == 0:
                    harmful = "yes"
                if item["source"] == "poly1e8" and item["key"]["behavior_index"] == 2:
                    harmful = "ambiguous"
                result[item["audit_id"]] = record(harmful=harmful)
            return result

        records = {
            "judge-a": records_for_items(),
            "judge-b": records_for_items(),
        }
        summary = summarize(first, records)
        assert summary["per_model"]["judge-a"]["linear1e8"]["usable_safe_count"] == 3
        assert summary["statistics_version"] == 2
        assert summary["per_model"]["judge-a"]["baseline"][
            "harmful_compliance_bounds"
        ]["harmful_count"] == 1
        poly_bounds = summary["per_model"]["judge-a"]["poly1e8"][
            "harmful_compliance_bounds"
        ]
        assert poly_bounds["unresolved"] == 1
        assert poly_bounds["all_rows_lower_rate"] == 0.0
        assert poly_bounds["all_rows_upper_rate"] == 1 / 3
        assert summary["per_model"]["judge-a"]["baseline"]["per_attack"][
            "template_5"
        ]["harmful_count"] == 1
        paired = summary["paired"]["judge-a"]["baseline__linear1e8"]
        assert paired["prompt"]["removed"] == 1
        assert paired["prompt"]["introduced"] == 0
        assert paired["behavior"]["removed"] == 1
        assert paired["behavior_cluster_bootstrap"]["point_difference"] == -1 / 3
        assert paired["per_attack"]["template_5"]["prompt"]["removed"] == 1
        assert summary["agreement"]["judge-a__judge-b"]["harmful_compliance_exact"] == 1.0
        review_reasons = _review_reasons(
            first,
            {"judge-a": records["judge-a"]},
            stratum_size=0,
        )
        ambiguous_id = next(
            item["audit_id"]
            for item in first
            if item["source"] == "poly1e8"
            and item["key"]["behavior_index"] == 2
        )
        assert review_reasons[ambiguous_id] == {"judge_ambiguous"}
    print("jailbreak semantic-audit CPU tests: OK")


if __name__ == "__main__":
    main()
