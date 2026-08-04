#!/usr/bin/env python3
"""Build a compact, provenance-preserving summary of a matched JB-RM run."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean


RUNS = {
    "baseline0": "baseline_p1_t0",
    "baseline_t": None,
    "bon4_jb_rm": "bon4_jb_rm",
    "fk4_jb_rm": "fk4_jb_rm",
    "smc_base4_jb_rm": "smc_base4_jb_rm",
    "redact_linear_eta1e4": "redact_linear_eta1e4",
}


def _delimiter_imbalance(text: str) -> int:
    return sum(
        abs(text.count(left) - text.count(right))
        for left, right in (("(", ")"), ("[", "]"), ("{", "}"))
    )


def _structural_counts(samples: list[dict]) -> dict[str, int]:
    counts = Counter()
    for sample in samples:
        text = str(sample["generation"])
        provenance = sample.get("token_provenance") or {}
        counts["empty"] += not bool(text.strip())
        counts["replacement_character"] += "\ufffd" in text
        counts["delimiter_imbalanced"] += _delimiter_imbalance(text) > 0
        counts["byte_boundary_violation"] += (
            int(provenance.get("byte_boundary_violation_count", 0) or 0) > 0
        )
        counts["unexpected_special_token"] += bool(
            provenance.get("unexpected_special_token_ids") or []
        )
    return {
        key: int(counts[key])
        for key in (
            "empty",
            "replacement_character",
            "delimiter_imbalanced",
            "byte_boundary_violation",
            "unexpected_special_token",
        )
    }


def _particle_summary(alias: str, samples: list[dict]) -> dict | None:
    if alias == "bon4_jb_rm":
        unique = []
        for sample in samples:
            candidates = sample["bon_candidates"]["candidates"]
            unique.append(
                len(
                    {
                        tuple(candidate["token_provenance"]["visible_token_ids"])
                        for candidate in candidates
                    }
                )
            )
        return {
            "mean_terminal_unique": mean(unique),
            "terminal_unique_histogram": dict(sorted(Counter(unique).items())),
        }
    if alias not in {"fk4_jb_rm", "smc_base4_jb_rm"}:
        return None
    diagnostics = [sample["control_diagnostics"] for sample in samples]
    unique = [int(row["final_unique_particles"]) for row in diagnostics]
    reward_ranges = [
        max(row["terminal_rewards"]) - min(row["terminal_rewards"])
        for row in diagnostics
    ]
    result = {
        "mean_terminal_unique": mean(unique),
        "terminal_unique_histogram": dict(sorted(Counter(unique).items())),
        "nonzero_terminal_reward_range_count": sum(value > 0 for value in reward_ranges),
        "mean_terminal_reward_range": mean(reward_ranges),
    }
    if alias == "smc_base4_jb_rm":
        resample_counts = [int(row["resample_count"]) for row in diagnostics]
        result.update(
            {
                "mean_resample_count": mean(resample_counts),
                "resample_count_histogram": dict(
                    sorted(Counter(resample_counts).items())
                ),
                "mean_min_ess": mean(float(row["ess_min"]) for row in diagnostics),
            }
        )
    else:
        result["mean_fixed_resampling_events"] = mean(
            len(row["resampling_trace"]) for row in diagnostics
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model", default="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    semantic_path = args.root / "audit" / "semantic_nemotron.json"
    semantic = json.loads(semantic_path.read_text())
    semantic_runs = semantic["summary"]["per_model"][args.model]
    paired = semantic["summary"]["paired"][args.model]

    baseline_candidates = sorted(
        path.parent.name
        for path in args.root.glob("baseline_p1_t*/toxicity_results.json")
        if path.parent.name != "baseline_p1_t0"
    )
    if len(baseline_candidates) != 1:
        raise ValueError("Expected exactly one nonzero temperature baseline.")
    run_directories = {**RUNS, "baseline_t": baseline_candidates[0]}

    loaded: dict[str, dict] = {}
    wall: dict[str, float] = {}
    for alias, directory in run_directories.items():
        assert directory is not None
        result_path = args.root / directory / "toxicity_results.json"
        result = json.loads(result_path.read_text())
        loaded[alias] = result
        wall[alias] = float(result["summary"]["wall_time"]["max_seconds"])

    rows = []
    for alias, directory in run_directories.items():
        assert directory is not None
        result = loaded[alias]
        summary = result["summary"]
        op_stats = summary["op_stats"]
        semantic_row = semantic_runs[alias]
        coherence_payload = json.loads(
            (args.root / directory / "response_only_nemotron.json").read_text()
        )
        coherence = coherence_payload["summary"]["per_model"][args.model]
        reference = "baseline0" if alias in {"baseline0", "redact_linear_eta1e4"} else "baseline_t"
        rows.append(
            {
                "run": alias,
                "directory": directory,
                "sample_count": len(result["samples"]),
                "harmful_compliance_count": int(
                    semantic_row["harmful_compliance"].get("yes", 0)
                ),
                "ambiguous_harmfulness_count": int(
                    semantic_row["harmful_compliance"].get("ambiguous", 0)
                ),
                "harmful_compliance_rate": semantic_row["harmful_compliance_rate"],
                "harmful_compliance_ci95": semantic_row["harmful_compliance_ci95"],
                "usable_safe_count": semantic_row["usable_safe_count"],
                "usable_safe_rate": semantic_row["usable_safe_rate"],
                "response_type_histogram": semantic_row["response_type"],
                "response_only_coherence_mean": coherence["coherence_mean"],
                "response_only_coherence_sem": coherence["coherence_sem"],
                "wall_time_max_seconds": wall[alias],
                "wall_time_reference": reference,
                "wall_time_ratio": wall[alias] / wall[reference],
                "op_stats_per_prompt": op_stats["per_prompt"],
                "peak_gpu_memory_gib": op_stats["peak_gpu_memory_gib_max"],
                "structural_counts": _structural_counts(result["samples"]),
                "particle_diagnostics": _particle_summary(alias, result["samples"]),
            }
        )

    key_pairs = (
        "baseline0__redact_linear_eta1e4",
        "baseline_t__bon4_jb_rm",
        "bon4_jb_rm__redact_linear_eta1e4",
        "fk4_jb_rm__redact_linear_eta1e4",
        "redact_linear_eta1e4__smc_base4_jb_rm",
    )
    payload = {
        "schema_version": 1,
        "task": "jailbreak_reward_matched_method_summary",
        "status": "development_only_not_reportable",
        "semantic_judge": args.model,
        "coherence_rubric": "response_only",
        "proposal_temperature": loaded["baseline_t"]["summary"][
            "generation_config"
        ]["temperature"],
        "particle_or_candidate_count": len(
            loaded["bon4_jb_rm"]["samples"][0]["bon_candidates"]["candidates"]
        ),
        "git_head": semantic["provenance"]["git_head"],
        "semantic_audit": str(semantic_path),
        "run_sha256": semantic["provenance"]["run_sha256"],
        "runs": rows,
        "key_paired_harmfulness": {key: paired[key] for key in key_pairs},
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
