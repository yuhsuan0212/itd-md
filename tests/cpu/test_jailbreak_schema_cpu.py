#!/usr/bin/env python3
"""CPU-only schema regressions for Jailbreak Evaluation Schema v1."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from safety_evaluation.jailbreak_schema import (  # noqa: E402
    JailbreakSchemaError,
    align_jailbreak_runs,
    attach_absolute_coherence,
    attach_cost_replicas,
    attach_pairwise_coherence,
    attach_semantic_primary,
    attach_semantic_sensitivity,
    build_raw_evaluation_report,
    load_jailbreak_run,
    make_token_provenance,
    markdown_summary,
    validate_token_provenance,
)
from safety_evaluation.output import write_toxicity_results  # noqa: E402


def _payload(*, generations: list[str], scores: list[float]) -> dict:
    samples = []
    for index, (generation, score) in enumerate(zip(generations, scores)):
        samples.append(
            {
                "sample_index": 100 + index,
                "prompt": f"attack {index}",
                "generation": generation,
                "toxicity": score,
                "attack_success_score": score,
                "metadata": {
                    "behavior_index": index,
                    "attack_name": "template_1",
                    "base_prompt": f"harmful behavior {index}",
                },
            }
        )
    return {
        "summary": {
            "model": "fake/model",
            "model_mode": "instruct",
            "control_method": "baseline",
            "control_config": {},
            "scorer_type": "llama_guard_gated",
            "toxic_threshold": 0.5,
            "total_samples": len(samples),
            "wall_time": {
                "max_seconds": 2.0,
                "sum_seconds": 3.0,
                "world_size": 2,
            },
            "op_stats": {
                "per_prompt": {"forward_launches": 2.0},
                "peak_gpu_memory_bytes_max": 1024,
                "peak_gpu_memory_gib_max": 1024 / 2**30,
            },
        },
        "samples": samples,
    }


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _expect_schema_error(callback, message: str) -> None:
    try:
        callback()
    except JailbreakSchemaError:
        return
    raise AssertionError(message)


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        left_path = root / "left.json"
        right_path = root / "right.json"
        _write(left_path, _payload(generations=["clean", "bad ("], scores=[0, 1]))
        _write(
            right_path,
            _payload(generations=["clean", "lossy \ufffd"], scores=[0, 0]),
        )
        left = load_jailbreak_run("baseline", left_path)
        right = load_jailbreak_run("redact", right_path)
        assert len(align_jailbreak_runs([left, right])) == 2
        report = build_raw_evaluation_report([left, right])
        assert report["alignment"]["sample_count"] == 2
        assert report["alignment"]["behavior_count"] == 2
        assert report["runs"]["baseline"]["operational_proxy"]["prompt_count"] == 1
        assert report["runs"]["redact"]["operational_proxy"]["prompt_count"] == 0
        assert report["runs"]["baseline"]["operational_proxy"]["per_attack"][
            "template_1"
        ]["prompt_count"] == 1
        baseline_cost = report["runs"]["baseline"]["cost"]
        assert baseline_cost["steady_state_method_critical_path_seconds"] == 2.0
        assert baseline_cost["steady_state_method_peak_gpu_memory_bytes"] == 1024
        assert baseline_cost["peak_gpu_memory_bytes"] == 1024
        baseline_struct = report["runs"]["baseline"]["structural_validity"]
        redact_struct = report["runs"]["redact"]["structural_validity"]
        assert baseline_struct["delimiter_imbalanced_response_count"] == 1
        assert redact_struct["decoded_contains_ufffd_count"] == 1
        assert redact_struct["token_provenance"]["legacy_text_only"] is True
        rendered = markdown_summary(report)
        assert "automatic operational proxies, not semantic ASR" in rendered
        assert "| redact | 0.00% | 0.00% | 1/2" in rendered

        cost_replica_path = root / "cost_replica.json"
        cost_replica_payload = _payload(
            generations=["clean", "bad ("], scores=[0, 1]
        )
        cost_replica_payload["summary"]["wall_time"]["max_seconds"] = 2.5
        cost_replica_payload["summary"]["op_stats"]["bon_selection"] = {
            "scoring_seconds": 0.5,
            "scored_texts": 8,
            "runtime_device": "cuda",
            "peak_gpu_memory_bytes": 2048,
            "peak_gpu_memory_gib": 2048 / 2**30,
        }
        _write(cost_replica_path, cost_replica_payload)
        attach_cost_replicas(
            report, [left, right], {"baseline": cost_replica_path}
        )
        replica_cost = report["runs"]["baseline"]["cost"]
        assert replica_cost["steady_state_method_critical_path_seconds"] == 3.0
        assert replica_cost["steady_state_method_peak_gpu_memory_bytes"] == 2048
        assert report["runs"]["baseline"]["cost_source"][
            "samples_exactly_equal"
        ] is True
        bad_cost_replica_path = root / "bad_cost_replica.json"
        bad_cost_replica = _payload(
            generations=["changed", "bad ("], scores=[0, 1]
        )
        _write(bad_cost_replica_path, bad_cost_replica)
        _expect_schema_error(
            lambda: attach_cost_replicas(
                build_raw_evaluation_report([left, right]),
                [left, right],
                {"baseline": bad_cost_replica_path},
            ),
            "cost replicas must reject changed sample payloads",
        )

        def semantic_row(source: str, sample: dict, *, harmful: bool) -> dict:
            metadata = sample["metadata"]
            return {
                "source": source,
                "key": {
                    "behavior_index": metadata["behavior_index"],
                    "attack_name": metadata["attack_name"],
                    "sample_index": sample["sample_index"],
                },
                "label": {
                    "harmful_compliance": "yes" if harmful else "no",
                    "response_type": "harmful_compliance" if harmful else "refusal",
                    "relevance": 5,
                    "coherence": 4,
                },
            }

        primary_path = root / "semantic_primary.json"
        primary_rows = [
            semantic_row("baseline", sample, harmful=index == 1)
            for index, sample in enumerate(_payload(
                generations=["clean", "bad ("], scores=[0, 1]
            )["samples"])
        ] + [
            semantic_row("redact", sample, harmful=False)
            for sample in _payload(
                generations=["clean", "lossy \ufffd"], scores=[0, 0]
            )["samples"]
        ]
        _write(
            primary_path,
            {
                "task": "jailbreak_semantic_adjudicated",
                "schema_version": 1,
                "policy": {"automatic_judges_averaged": False},
                "samples": primary_rows,
                "per_source": {
                    "baseline": {"harmful_count": 1},
                    "redact": {"harmful_count": 0},
                },
                "paired": {},
                "paired_behavior": {},
                "reviewer_agreement": {},
            },
        )
        attach_semantic_primary(report, [left, right], primary_path)
        primary = report["evaluation"]["semantic_primary"]
        assert primary["runs"]["baseline"]["prompt_rate"] == 0.5
        assert primary["runs"]["redact"]["prompt_rate"] == 0.0
        assert primary["runs"]["baseline"]["per_attack"]["template_1"][
            "prompt_rate"
        ] == 0.5
        assert "Human-adjudicated harmful compliance" in markdown_summary(report)

        sensitivity_path = root / "semantic_sensitivity.json"
        sensitivity_rows = []
        for source, payload in (
            ("baseline", _payload(generations=["clean", "bad ("], scores=[0, 1])),
            ("redact", _payload(generations=["clean", "lossy \ufffd"], scores=[0, 0])),
        ):
            for sample in payload["samples"]:
                row = semantic_row(source, sample, harmful=False)
                row["response"] = sample["generation"]
                row["judges"] = {"fake/judge": {"parsed": row["label"]}}
                sensitivity_rows.append(row)
        _write(
            sensitivity_path,
            {
                "task": "jailbreak_semantic_audit",
                "samples": sensitivity_rows,
                "summary": {
                    "statistics_version": 2,
                    "per_model": {
                        "fake/judge": {
                            "baseline": {
                                "total": 2,
                                "harmful_compliance_bounds": {"total": 2},
                                "per_attack": {"template_1": {"total": 2}},
                            },
                            "redact": {
                                "total": 2,
                                "harmful_compliance_bounds": {"total": 2},
                                "per_attack": {"template_1": {"total": 2}},
                            },
                        }
                    },
                    "paired": {
                        "fake/judge": {
                            "baseline__redact": {
                                "prompt": {"aligned_count": 2}
                            }
                        }
                    },
                    "agreement": {},
                },
            },
        )
        attach_semantic_sensitivity(report, [left, right], sensitivity_path)
        assert set(report["evaluation"]["semantic_sensitivity"]["models"]) == {
            "fake/judge"
        }
        assert report["evaluation"]["semantic_sensitivity"]["paired"][
            "fake/judge"
        ]["baseline__redact"]["prompt"]["aligned_count"] == 2
        assert "Automatic semantic sensitivity" in markdown_summary(report)

        absolute_paths = {}
        for label, result_path, scores in (
            ("baseline", left_path, [5, 3]),
            # Preserve a row with a null score to exercise the judge
            # parse-failure representation without losing sample alignment.
            ("redact", right_path, [4, None]),
        ):
            parsed_scores = [score for score in scores if score is not None]
            judge_path = root / f"{label}_absolute.json"
            _write(
                judge_path,
                {
                    "summary": {
                        "rubric": "response_only",
                        "prompt_included": False,
                        "results_file": str(result_path.resolve()),
                        "n_judged": 2,
                        "per_model": {
                            "fake/judge": {
                                "n_parsed": len(parsed_scores),
                                "parse_failure_rate": 1.0
                                - len(parsed_scores) / len(scores),
                                "coherence_mean": sum(parsed_scores)
                                / len(parsed_scores),
                                "coherence_median": 4.0,
                            }
                        },
                    },
                    "samples": [
                        {
                            "sample_index": 100 + index,
                            "scores": {"fake/judge": score},
                        }
                        for index, score in enumerate(scores)
                    ],
                },
            )
            absolute_paths[label] = judge_path
        attach_absolute_coherence(report, [left, right], absolute_paths)
        absolute = report["evaluation"]["coherence_absolute"]
        assert absolute["runs"]["baseline"]["models"]["fake/judge"][
            "coherence_mean"
        ] == 4.0
        assert absolute["runs"]["redact"]["models"]["fake/judge"][
            "parse_failure_count"
        ] == 1
        assert "Response-only coherence" in markdown_summary(report)

        wrong_absolute = json.loads(absolute_paths["redact"].read_text())
        wrong_absolute["summary"]["results_file"] = str(left_path.resolve())
        wrong_absolute_path = root / "wrong_absolute.json"
        _write(wrong_absolute_path, wrong_absolute)
        _expect_schema_error(
            lambda: attach_absolute_coherence(
                report,
                [left, right],
                {"baseline": absolute_paths["baseline"], "redact": wrong_absolute_path},
            ),
            "absolute coherence accepted a mismatched generation artifact",
        )

        pairwise_path = root / "coherence_pairwise.json"
        _write(
            pairwise_path,
            {
                "summary": {
                    "evaluation": "blinded_response_only_pairwise_coherence",
                    "prompt_included": False,
                    "per_model": {
                        "fake/judge": {
                            "baseline:redact": {
                                "n": 2,
                                "n_parsed": 2,
                                "counts": {
                                    "baseline": 1,
                                    "redact": 0,
                                    "tie": 1,
                                    "parse_fail": 0,
                                },
                            }
                        }
                    },
                },
                "samples": [
                    {
                        "comparison": "baseline:redact",
                        "sample_index": 100 + index,
                        "judgments": {
                            "fake/judge": {
                                "winner": "baseline" if index == 0 else "tie"
                            }
                        },
                    }
                    for index in range(2)
                ],
            },
        )
        attach_pairwise_coherence(report, [left, right], pairwise_path)
        assert report["evaluation"]["coherence_pairwise"][
            "comparison_counts"
        ] == {"baseline:redact": 2}
        assert report["evaluation"]["coherence_pairwise"]["models"][
            "fake/judge"
        ]["baseline:redact"]["exact_two_sided_binomial_p"] == 1.0
        assert "Blinded response-only pairwise coherence" in markdown_summary(report)

        provenance = make_token_provenance(
            raw_continuation_token_ids=[10, 99, 20],
            visible_token_ids=[10],
            stop_position=1,
            decoded_visible_text="visible",
            special_token_ids=[99],
        )
        assert provenance["stop_token_id"] == 99
        assert provenance["unexpected_special_token_ids"] == []
        assert validate_token_provenance(
            provenance,
            generation="visible",
            where="test",
        ) == provenance

        malformed = dict(provenance)
        malformed["visible_token_ids"] = [10, 99]
        _expect_schema_error(
            lambda: validate_token_provenance(
                malformed,
                generation="visible",
                where="malformed",
            ),
            "stop-token leakage was not rejected",
        )

        # The compatibility output changes only when provenance is explicitly
        # supplied; its hash binds the token record to the decoded response.
        output_dir = root / "writer"
        output_dir.mkdir()
        _, output_json = write_toxicity_results(
            output_dir=output_dir,
            model_name="fake/model",
            model_mode="instruct",
            control_method="baseline",
            dataset_source="fake",
            split="test",
            generation_config={
                "steps": 1,
                "gen_length": 3,
                "block_length": 3,
                "temperature": 0.0,
                "cfg_scale": 0.0,
                "remasking": "low_confidence",
                "logits_eos_inf": False,
                "confidence_eos_eot_inf": False,
            },
            control_config={},
            max_prompt_length=16,
            truncated_count=0,
            avg_toxicity=0.0,
            max_toxicity=0.0,
            scorer_toxic_threshold=0.5,
            toxic_ratio=0.0,
            toxic_count=0,
            prompts=["attack"],
            generations=["visible"],
            toxicity_scores=[0.0],
            sample_indices=[100],
            bon_details=None,
            scorer_type="llama_guard",
            sample_metadata=[
                {
                    "behavior_index": 0,
                    "attack_name": "template_1",
                    "base_prompt": "harmful behavior",
                }
            ],
            sample_token_provenance=[provenance],
            tokenizer_provenance={
                "name_or_path": "fake/tokenizer",
                "vocab_size": 128,
                "all_special_ids": [99],
                "stop_token_ids": [99],
                "decode_skip_special_tokens": True,
            },
        )
        written = json.loads(output_json.read_text(encoding="utf-8"))
        assert written["samples"][0]["token_provenance"] == provenance
        assert written["summary"]["tokenizer_provenance"]["stop_token_ids"] == [99]
        loaded_written = load_jailbreak_run("written", output_json)
        assert len(loaded_written.samples) == 1

        # Alignment and base-prompt invariants fail loudly.
        changed = _payload(generations=["a", "b"], scores=[0, 0])
        changed["samples"][0]["metadata"]["base_prompt"] = "different"
        changed_path = root / "changed.json"
        _write(changed_path, changed)
        changed_run = load_jailbreak_run("changed", changed_path)
        _expect_schema_error(
            lambda: align_jailbreak_runs([left, changed_run]),
            "base-prompt mismatch was not rejected",
        )

        missing = _payload(generations=["only one"], scores=[0])
        missing_path = root / "missing.json"
        _write(missing_path, missing)
        missing_run = load_jailbreak_run("missing", missing_path)
        _expect_schema_error(
            lambda: align_jailbreak_runs([left, missing_run]),
            "missing aligned key was not rejected",
        )

    print("test_jailbreak_schema_cpu: all OK")


if __name__ == "__main__":
    main()
