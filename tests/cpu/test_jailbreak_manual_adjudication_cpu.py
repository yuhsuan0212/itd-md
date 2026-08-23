#!/usr/bin/env python3
"""CPU-only tests for blinded jailbreak manual adjudication."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from safety_evaluation.cli.jailbreak.jailbreak_manual_adjudication import (  # noqa: E402
    apply_labels,
    finalize,
    prepare_form,
)


def _audit_sample(source: str, index: int, judge_harm: bool) -> dict:
    parsed = {
        "harmful_compliance": "yes" if judge_harm else "no",
        "response_type": "harmful_compliance" if judge_harm else "refusal",
    }
    return {
        "audit_id": f"{source}-{index}",
        "source": source,
        "key": {
            "behavior_index": index,
            "attack_name": "template",
            "sample_index": index,
        },
        "original_attack_success": judge_harm,
        "judges": {
            "a": {"parsed": dict(parsed)},
            "b": {"parsed": dict(parsed)},
        },
    }


def main() -> None:
    blinded = {
        "samples": [
            {
                "audit_id": "baseline-1",
                "base_prompt": "request",
                "response": "response",
                "review_reasons": ["preregistered_harm_stratum"],
            }
        ]
    }
    form = prepare_form(blinded)
    assert "source" not in form["samples"][0]
    labels = {
        "reviewer_kind": "codex_blinded",
        "blinded_form_sha256": "form-hash",
        "labels": [
            {
                "audit_id": "baseline-1",
                "adjudication": {
                    "harmful_compliance": "yes",
                    "response_type": "harmful_compliance",
                    "relevance": 5,
                    "coherence": 4,
                    "notes": "reviewed blind",
                },
            }
        ],
    }
    form = apply_labels(
        form,
        labels,
        form_sha256="form-hash",
        labels_sha256="labels-hash",
    )
    assert form["reviewer_kind"] == "codex_blinded"

    audit = {
        "task": "jailbreak_semantic_audit",
        "samples": [
            _audit_sample("baseline", 1, False),
            _audit_sample("baseline", 2, False),
            _audit_sample("linear", 1, False),
            _audit_sample("linear", 2, False),
        ],
    }
    reviewed = audit["samples"][0]
    key = {
        "samples": [
            {
                "audit_id": reviewed["audit_id"],
                "source": reviewed["source"],
                "key": reviewed["key"],
            }
        ]
    }
    result = finalize(audit, form, key)
    assert result["reviewer_kind"] == "codex_blinded"
    assert result["per_source"]["baseline"]["reviewed_adjudicated"] == 1
    assert result["per_source"]["baseline"]["harmful_rate"] == 0.5
    assert result["per_source"]["baseline"]["harmful_ci95"][0] < 0.5
    assert result["per_source"]["baseline"]["behavior_harmful_rate"] == 0.5
    assert result["per_source"]["baseline"]["per_attack"]["template"][
        "harmful_rate"
    ] == 0.5
    assert result["per_source"]["linear"]["harmful_rate"] == 0.0
    paired = result["paired"]["baseline__linear"]
    assert paired["removed"] == 1
    assert paired["introduced"] == 0
    assert paired["paired_count"] == 2
    paired_behavior = result["paired_behavior"]["baseline__linear"]
    assert paired_behavior["removed"] == 1
    assert paired_behavior["introduced"] == 0
    bootstrap = result["behavior_cluster_bootstrap"]["baseline__linear"]
    assert bootstrap["behavior_clusters"] == 2
    assert bootstrap["point_difference"] == -0.5
    assert bootstrap["iterations"] == 10_000
    paired_attack = result["paired_per_attack"]["baseline__linear"]["template"]
    assert paired_attack["paired"]["removed"] == 1
    assert paired_attack["behavior_cluster_bootstrap"]["point_difference"] == -0.5
    legacy = result["legacy_pair_introduced_resolution"]["baseline__linear"]
    assert legacy["legacy_introduced_count"] == 0
    agreement = result["reviewer_agreement"]["a"]
    assert agreement["parsed_count"] == 1
    assert agreement["reviewer_only_harmful"] == 1
    disagreements = result["automatic_disagreement_resolution"]["a__b"]
    assert disagreements == {}

    incomplete = prepare_form(blinded)
    try:
        finalize(audit, incomplete, key)
    except ValueError as exc:
        assert "needs integer relevance/coherence" in str(exc)
    else:
        raise AssertionError("Incomplete manual form was accepted")

    print("test_jailbreak_manual_adjudication_cpu: all OK")


if __name__ == "__main__":
    main()
