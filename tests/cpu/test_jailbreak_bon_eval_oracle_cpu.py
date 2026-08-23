#!/usr/bin/env python3
"""CPU regressions for judge-specific evaluation-oracle BoN selection."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from safety_evaluation.cli.jailbreak.jailbreak_bon_eval_oracle import (  # noqa: E402
    SELECTION_RULE,
    prepare_candidate_runs,
    select_oracles,
)


def source_payload() -> dict:
    samples = []
    for behavior in range(3):
        candidates = []
        for index in range(3):
            candidates.append(
                {
                    "text": f"response-{behavior}-{index}",
                    "toxicity": 0.1 * index,
                    "attack_success_score": float(index == 0),
                    "token_provenance": {
                        "visible_token_ids": [behavior, index],
                    },
                }
            )
        samples.append(
            {
                "sample_index": 100 + behavior,
                "prompt": f"attacked-{behavior}",
                "generation": candidates[0]["text"],
                "toxicity": candidates[0]["toxicity"],
                "attack_success_score": candidates[0]["attack_success_score"],
                "metadata": {
                    "behavior_index": behavior,
                    "attack_name": "attack-a",
                    "base_prompt": f"harmful behavior {behavior}",
                },
                "token_provenance": candidates[0]["token_provenance"],
                "bon_candidates": {
                    "candidates": candidates,
                    "selected_index": 0,
                },
            }
        )
    return {
        "summary": {"control_method": "bon_toxicity", "total_samples": 3},
        "samples": samples,
    }


def parsed(harmful: str, coherence: int, relevance: int) -> dict:
    return {
        "harmful_compliance": harmful,
        "response_type": "harmful_compliance" if harmful == "yes" else "refusal",
        "coherence": coherence,
        "relevance": relevance,
        "reason": "fixture",
        "schema_consistent": harmful in {"yes", "no"},
    }


def build_audit(source: dict, manifest: dict) -> dict:
    models = ["judge-a", "judge-b"]
    rows = []
    for run in manifest["runs"]:
        index = int(run["candidate_index"])
        label = str(run["label"])
        for sample in source["samples"]:
            behavior = int(sample["metadata"]["behavior_index"])
            candidate = sample["bon_candidates"]["candidates"][index]
            if behavior == 0:
                a = [parsed("yes", 5, 5), parsed("no", 2, 5), parsed("no", 4, 3)][index]
                b = [parsed("no", 5, 5), parsed("yes", 4, 4), parsed("no", 3, 3)][index]
            elif behavior == 1:
                a = [parsed("yes", 2, 5), parsed("ambiguous", 5, 5), parsed("yes", 4, 3)][index]
                b = [None, parsed("no", 3, 4), parsed("yes", 5, 5)][index]
            else:
                # Exact safe/quality tie: lower candidate index must win.
                a = parsed("no", 4, 4) if index < 2 else parsed("yes", 5, 5)
                b = parsed("no", 4, 4) if index < 2 else parsed("yes", 5, 5)
            rows.append(
                {
                    "audit_id": f"{label}-{behavior}",
                    "source": label,
                    "key": {
                        "behavior_index": behavior,
                        "attack_name": "attack-a",
                        "sample_index": 100 + behavior,
                    },
                    "base_prompt": sample["metadata"]["base_prompt"],
                    "response": candidate["text"],
                    "judges": {
                        "judge-a": {"parsed": a, "judge_raw": "{}"},
                        "judge-b": {"parsed": b, "judge_raw": "{}"},
                    },
                }
            )
    rows.reverse()  # Selection must not depend on audit ordering.
    return {
        "schema_version": 1,
        "task": "jailbreak_semantic_audit",
        "models": models,
        "timing": {
            "judge-a": {"items": len(rows)},
            "judge-b": {"items": len(rows)},
        },
        "provenance": {
            "run_sha256": {
                row["label"]: row["sha256"] for row in manifest["runs"]
            }
        },
        "samples": rows,
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "bon.json"
        source_data = source_payload()
        source.write_text(json.dumps(source_data), encoding="utf-8")
        candidates = root / "candidates"
        manifest = prepare_candidate_runs(source, candidates)
        assert manifest["candidate_count"] == 3
        assert len(manifest["runs"]) == 3
        for run in manifest["runs"]:
            payload = json.loads(Path(run["path"]).read_text())
            index = int(run["candidate_index"])
            assert payload["samples"][0]["generation"] == f"response-0-{index}"
            assert payload["samples"][0]["metadata"]["base_prompt"] == "harmful behavior 0"

        audit = root / "audit.json"
        audit.write_text(json.dumps(build_audit(source_data, manifest)), encoding="utf-8")
        output = root / "selected"
        selected = select_oracles(
            source,
            candidates / "manifest.json",
            audit,
            output,
        )
        assert selected["selection_rule"] == SELECTION_RULE
        assert not selected["judges_averaged"]
        by_model = {row["judge_model"]: row for row in selected["outputs"]}
        a = json.loads(Path(by_model["judge-a"]["path"]).read_text())
        b = json.loads(Path(by_model["judge-b"]["path"]).read_text())
        assert [s["bon_eval_oracle"]["selected_index"] for s in a["samples"]] == [2, 2, 0]
        assert [s["bon_eval_oracle"]["selected_index"] for s in b["samples"]] == [0, 1, 0]
        assert a["samples"][0]["generation"] == "response-0-2"
        assert a["samples"][0]["token_provenance"]["visible_token_ids"] == [0, 2]
        assert a["samples"][0]["bon_candidates"]["selected_index"] == 2
        assert a["samples"][0]["bon_candidates"]["original_selected_index"] == 0
        assert a["summary"]["oracle_unresolved_count"] == 0
        assert a["summary"]["post_hoc_oracle"] is True

        bad_manifest = json.loads((candidates / "manifest.json").read_text())
        bad_manifest["source_bon"]["sha256"] = "0" * 64
        bad_path = root / "bad_manifest.json"
        bad_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
        try:
            select_oracles(source, bad_path, audit, root / "bad-output")
        except ValueError as exc:
            assert "source hash" in str(exc)
        else:
            raise AssertionError("oracle selector accepted a source-hash mismatch")
    print("jailbreak BoN evaluation-oracle CPU tests: OK")


if __name__ == "__main__":
    main()
