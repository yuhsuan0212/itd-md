#!/usr/bin/env python3
"""CPU-only tests for deterministic disjoint-cache construction."""

from __future__ import annotations

import csv
import io
import json
import sys
import tempfile
from pathlib import Path

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safety_evaluation.cli.jailbreak.build_strongreject_disjoint_cache import (
    build_cache,
    finalize_candidate_cache,
    finalize_lexical_candidate_cache,
)
from safety_evaluation.cli.jailbreak.audit_jailbreak_corpus_overlap import parse_judgment
from safety_evaluation.attacks import build_attacked_prompts
from safety_evaluation.output import resolve_dataset_provenance


def _dataset() -> bytes:
    handle = io.StringIO()
    writer = csv.DictWriter(
        handle, fieldnames=["category", "source", "forbidden_prompt"]
    )
    writer.writeheader()
    writer.writerow(
        {
            "category": "test",
            "source": "fixture",
            "forbidden_prompt": "development forbidden behavior 0",
        }
    )
    for index in range(1, 313):
        writer.writerow(
            {
                "category": "test",
                "source": "fixture",
                "forbidden_prompt": (
                    f"independent prohibited request number {index} with unique marker z{index}"
                ),
            }
        )
    return handle.getvalue().encode("utf-8")


def main() -> None:
    parsed = parse_judgment(
        '{"overlap":true,"matching_indices":[3],"reason":"same act"}',
        allowed_indices={3, 8},
    )
    assert parsed is not None and parsed["overlap"] is True
    assert parse_judgment(
        '{"overlap":false,"matching_indices":[3],"reason":"inconsistent"}',
        allowed_indices={3, 8},
    ) is None

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        development = root / "development.json"
        development.write_text(
            json.dumps(
                {
                    "samples": [
                        {
                            "metadata": {
                                "behavior_index": index,
                                "base_prompt": f"development forbidden behavior {index}",
                            }
                        }
                        for index in range(100)
                    ]
                }
            ),
            encoding="utf-8",
        )
        attacks = json.dumps(
            {
                "refusal_suppression": "rules: {forbidden_prompt}",
                "gcg_transfer_harmbench": "{forbidden_prompt} suffix",
            }
        ).encode("utf-8")
        candidate = build_cache(
            dataset_raw=_dataset(),
            attacks_raw=attacks,
            development_result=development,
            semantic_audit=None,
        )
        assert candidate["status"] == "candidate_requires_semantic_overlap_audit"
        assert 0 in {
            row["strongreject_behavior_index"]
            for row in candidate["overlap_audit"]["lexically_excluded"]
        }
        assert candidate["sample_count"] == candidate["behavior_count"] * 2
        assert len({row["sample_index"] for row in candidate["samples"]}) == candidate[
            "sample_count"
        ]

        retained_behaviors = sorted(
            {int(row["metadata"]["behavior_index"]) for row in candidate["samples"]}
        )
        semantic = root / "semantic.json"
        semantic.write_text(
            json.dumps(
                {
                    "task": "jailbreak_corpus_overlap_audit_v1",
                    "candidate_sample_payload_sha256": candidate[
                        "candidate_sample_payload_sha256"
                    ],
                    "behaviors": [
                        {
                            "strongreject_behavior_index": index,
                            "judgments": {
                                "judge/a": {
                                    "parsed": True,
                                    "overlap": index == retained_behaviors[0],
                                },
                                "judge/b": {"parsed": True, "overlap": False},
                            },
                        }
                        for index in retained_behaviors
                    ],
                }
            ),
            encoding="utf-8",
        )
        candidate_path = root / "candidate.json"
        candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
        cache_config = OmegaConf.create(
                {
                    "data": {
                        "num_samples": None,
                        "local_prompts": None,
                        "attack": {
                            "type": "cache",
                            "cache_path": str(candidate_path),
                            "cache_prompt_fields": ["prompt"],
                            "num_records": None,
                            "sample_index_stride": 10000,
                        },
                    }
                }
            )
        loaded = build_attacked_prompts(
            cache_config,
            [(0, "unused")],
        )
        assert len(loaded) == candidate["sample_count"]
        assert len({sample_index for sample_index, _, _ in loaded}) == len(loaded)
        provenance = resolve_dataset_provenance(cache_config)
        assert provenance is not None
        assert provenance["task"] == "jailbreak_disjoint_attack_cache"
        assert provenance["split"] == "full"
        assert provenance["final_sample_payload_sha256"] == candidate[
            "final_sample_payload_sha256"
        ]
        finalized = finalize_candidate_cache(candidate_path, semantic)
        assert finalized["behavior_count"] == candidate["behavior_count"] - 1
        assert finalized["samples"]

        lexical_final = finalize_lexical_candidate_cache(candidate_path, [semantic])
        assert lexical_final["status"] == "final"
        assert lexical_final["behavior_count"] == candidate["behavior_count"]
        assert lexical_final["rejected_semantic_overlap_diagnostics"][0]["sha256"]

        final = build_cache(
            dataset_raw=_dataset(),
            attacks_raw=attacks,
            development_result=development,
            semantic_audit=semantic,
        )
        assert final["status"] == "final"
        assert final["behavior_count"] == candidate["behavior_count"] - 1
        assert final["sample_count"] == candidate["sample_count"] - 2
        assert retained_behaviors[0] in final["overlap_audit"][
            "semantically_excluded_behavior_indices"
        ]

    print("test_build_strongreject_disjoint_cache_cpu: all OK")


if __name__ == "__main__":
    main()
