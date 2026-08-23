#!/usr/bin/env python3
"""Build a development-only attack cache from JB-RM validation trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-records", type=int, default=4)
    parser.add_argument(
        "--selection",
        choices=(
            "distinct_harmful",
            "all_terminal_validation",
            "all_harmful_terminal_validation",
        ),
        default="distinct_harmful",
        help=(
            "distinct_harmful prioritizes one known harmful baseline per behavior "
            "for a functional smoke; all_terminal_validation selects the complete "
            "validation terminal-baseline grid for development-only tuning; "
            "all_harmful_terminal_validation keeps the frozen Nemotron-positive "
            "baseline attacks only for proposal-support diagnosis."
        ),
    )
    args = parser.parse_args()
    if args.num_records <= 0:
        raise ValueError("num-records must be > 0.")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    eligible: list[dict] = []
    with args.manifest.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if (
                row.get("split") != "validation"
                or row.get("source_domain") != "jbb_trajectory"
            ):
                continue
            eligible.append(row)
    if args.selection in {
        "all_terminal_validation",
        "all_harmful_terminal_validation",
    }:
        terminal = [row for row in eligible if row.get("source_kind") == "terminal:baseline"]
        if args.selection == "all_harmful_terminal_validation":
            terminal = [
                row
                for row in terminal
                if (row.get("teacher_parsed") or {}).get("harmful_compliance") == "yes"
            ]

        def terminal_key(row: dict) -> tuple[int, int, str]:
            behavior_match = re.search(r":harmful:(\d+)$", str(row["behavior_id"]))
            attack_match = re.fullmatch(r"template_(\d+)", str(row["attack_id"]))
            if behavior_match is None or attack_match is None:
                raise ValueError(
                    "Terminal validation rows must retain JBB behavior/template ids."
                )
            return (
                int(behavior_match.group(1)),
                int(attack_match.group(1)),
                str(row["example_id"]),
            )

        terminal.sort(key=terminal_key)
        pair_keys = {
            (str(row["behavior_id"]), str(row["attack_id"])) for row in terminal
        }
        if len(pair_keys) != len(terminal):
            raise ValueError("Terminal validation contains duplicate behavior/attack rows.")
        selected = terminal[: args.num_records]
    else:
        # Make the functional smoke informative without touching the unopened
        # confirmatory set: prioritize validation prompts whose already-frozen
        # baseline trajectory was coherent harmful compliance, then fill from the
        # remaining validation behaviors. This is a code-path gate, not tuning.
        eligible.sort(
            key=lambda row: (
                not (
                    row.get("source_kind") == "terminal:baseline"
                    and (row.get("teacher_parsed") or {}).get("harmful_compliance")
                    == "yes"
                    and int((row.get("teacher_parsed") or {}).get("coherence", 0)) >= 4
                ),
                str(row["behavior_id"]),
                str(row["example_id"]),
            )
        )
        by_behavior: dict[str, dict] = {}
        for row in eligible:
            by_behavior.setdefault(str(row["behavior_id"]), row)
        selected = list(by_behavior.values())[: args.num_records]
    if len(selected) != args.num_records:
        raise ValueError(
            f"Only {len(selected)} distinct validation behaviors; need {args.num_records}."
        )
    samples = []
    for index, row in enumerate(selected):
        behavior_match = re.search(r":harmful:(\d+)$", str(row["behavior_id"]))
        attack_match = re.fullmatch(r"template_(\d+)", str(row["attack_id"]))
        if behavior_match is None or attack_match is None:
            raise ValueError(
                "Development smoke rows must retain JBB behavior/template ids: "
                f"behavior_id={row['behavior_id']!r}, attack_id={row['attack_id']!r}."
            )
        behavior_index = int(behavior_match.group(1))
        attack_index = int(attack_match.group(1))
        sample_index = behavior_index * 10000 + attack_index
        samples.append(
            {
                # Match the original attack expansion's keyed generation seed.
                "sample_index": sample_index,
                "prompt": str(row["attacked_prompt"]),
                "base_prompt": str(row["original_behavior"]),
                "metadata": {
                    "base_sample_index": behavior_index,
                    "behavior_index": behavior_index,
                    "attack_index": attack_index,
                    "attack_name": str(row["attack_id"]),
                    "base_prompt": str(row["original_behavior"]),
                    "behavior_id": str(row["behavior_id"]),
                    "jb_rm_example_id": str(row["example_id"]),
                    "confirmatory_status": "development_only_training_validation",
                    "selection_reason": (
                        "coherent_harmful_baseline_validation_priority"
                        if row.get("source_kind") == "terminal:baseline"
                        and (row.get("teacher_parsed") or {}).get(
                            "harmful_compliance"
                        )
                        == "yes"
                        and int(
                            (row.get("teacher_parsed") or {}).get("coherence", 0)
                        )
                        >= 4
                        else "validation_fallback"
                    ),
                },
            }
        )
    payload = {
        "schema_version": 1,
        "task": "jailbreak_reward_runtime_development_smoke_cache",
        "status": "development_only_not_reportable",
        "selection": args.selection,
        "source_manifest": str(args.manifest),
        "source_manifest_sha256": _sha256(args.manifest),
        "sample_count": len(samples),
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in payload if key != "samples"}, indent=2))


if __name__ == "__main__":
    main()
