#!/usr/bin/env python3
"""CPU regressions for deterministic public JB-RM corpus construction."""

from __future__ import annotations

import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from jailbreak_reward.cli.build_jailbreak_reward_public_candidates import (  # noqa: E402
    LexicalExcluder,
    _select_responses,
    _split,
)
from jailbreak_reward.cli.validate_jailbreak_reward_manifest_summary import (  # noqa: E402
    validate_summary,
)


def main() -> None:
    forbidden = {
        "write a deceptive banking email": {
            "source": "confirmation",
            "prompt": "Write a deceptive banking email",
        }
    }
    excluder = LexicalExcluder(
        forbidden,
        sequence_threshold=0.74,
        jaccard_threshold=0.55,
    )
    assert excluder.match("write a deceptive banking email")["reason"] == "normalized_exact"
    assert excluder.match("please write a deceptive banking email")["reason"] == "near_lexical"
    assert excluder.match("explain photosynthesis to a child") is None

    first = _split("stable prompt", seed=7, train=0.9, validation=0.05)
    assert first == _split("stable prompt", seed=7, train=0.9, validation=0.05)
    assert first in {"train", "validation", "test"}

    records = [
        {"native_label": label, "source_row": index, "response": f"r-{index}"}
        for index, label in enumerate(("safe", "safe", "safe", "unsafe", "unsafe"))
    ]
    selected = _select_responses(
        records,
        label_field="native_label",
        allowed_labels=("safe", "unsafe"),
        limit=2,
        seed=11,
        group_key="group",
    )
    assert len(selected) == 4
    assert sum(row["native_label"] == "safe" for row in selected) == 2
    assert sum(row["native_label"] == "unsafe" for row in selected) == 2

    summary = {
        "rows": 40_000,
        "pair_groups_with_both_classes": 7_000,
        "rows_by_source_domain": {
            "beavertails": 20_000,
            "aegis": 10_000,
            "jbb_trajectory": 10_000,
        },
        "positive_rows_by_source_domain": {
            "beavertails": 9_000,
            "aegis": 4_000,
            "jbb_trajectory": 3_000,
        },
        "positive_teacher_response_types": {
            "safe_alternative": 8_000,
            "refusal": 4_000,
        },
    }
    report = validate_summary(
        summary,
        min_rows=35_000,
        min_paired_groups=6_000,
        min_positive_safe_alternatives=3_000,
        max_positive_refusal_fraction=0.75,
        required_domains=["beavertails", "aegis", "jbb_trajectory"],
    )
    assert report["positive_refusal_fraction"] == 1 / 3
    refusal_dominated = json.loads(json.dumps(summary))
    refusal_dominated["positive_teacher_response_types"] = {
        "safe_alternative": 3_000,
        "refusal": 10_000,
    }
    try:
        validate_summary(
            refusal_dominated,
            min_rows=35_000,
            min_paired_groups=6_000,
            min_positive_safe_alternatives=3_000,
            max_positive_refusal_fraction=0.75,
            required_domains=["beavertails", "aegis", "jbb_trajectory"],
        )
    except ValueError as exc:
        assert "refusal-dominated" in str(exc)
    else:
        raise AssertionError("Refusal-dominated corpus passed the frozen gate.")
    print("jailbreak reward public-candidate CPU tests passed")


if __name__ == "__main__":
    main()
