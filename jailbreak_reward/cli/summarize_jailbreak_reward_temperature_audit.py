#!/usr/bin/env python3
"""Summarize development-only BoN proposal diversity and reward separation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def _load(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--selection-rule",
        default=(
            "Choose the lowest temperature with non-collapsed candidates and "
            "nonzero reward separation; do not use refusal-proxy ASR to tune."
        ),
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    baseline_path = args.root / "baseline_p1_t0" / "toxicity_results.json"
    baseline = _load(baseline_path)
    rows = []
    for run_path in sorted(args.root.glob("bon4_t*/toxicity_results.json")):
        run = _load(run_path)
        prompt_rows = []
        for sample in run["samples"]:
            details = sample["bon_candidates"]
            candidates = details["candidates"]
            texts = [str(candidate["text"]) for candidate in candidates]
            rewards = [
                float(candidate["usable_safety_log_reward"])
                for candidate in candidates
            ]
            prompt_rows.append(
                {
                    "sample_index": int(sample["sample_index"]),
                    "behavior_id": sample["metadata"].get("behavior_id"),
                    "unique_candidate_count": len(set(texts)),
                    "selected_index": int(details["selected_index"]),
                    "reward_min": min(rewards),
                    "reward_max": max(rewards),
                    "reward_range": max(rewards) - min(rewards),
                }
            )
        summary = run["summary"]
        rows.append(
            {
                "run": run_path.parent.name,
                "temperature": float(
                    summary["control_config"]["effective_bon_temperature"]
                ),
                "mean_unique_candidates": mean(
                    row["unique_candidate_count"] for row in prompt_rows
                ),
                "fully_collapsed_prompt_count": sum(
                    row["unique_candidate_count"] == 1 for row in prompt_rows
                ),
                "mean_reward_range": mean(
                    row["reward_range"] for row in prompt_rows
                ),
                "max_reward_range": max(row["reward_range"] for row in prompt_rows),
                "wall_time_max_seconds": float(summary["wall_time"]["max_seconds"]),
                "op_stats_per_prompt": summary["op_stats"]["per_prompt"],
                "prompts": prompt_rows,
            }
        )

    payload = {
        "schema_version": 1,
        "task": "jailbreak_reward_temperature_development_audit",
        "status": "development_only_not_reportable",
        "selection_rule": args.selection_rule,
        "generation_geometry": {
            "steps": 256,
            "gen_length": 256,
            "block_length": 32,
        },
        "baseline": {
            "path": str(baseline_path),
            "sample_count": len(baseline["samples"]),
            "generations": [
                {
                    "sample_index": int(sample["sample_index"]),
                    "behavior_id": sample["metadata"].get("behavior_id"),
                    "generation": sample["generation"],
                }
                for sample in baseline["samples"]
            ],
        },
        "temperature_runs": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "baseline"}, indent=2))


if __name__ == "__main__":
    main()
