#!/usr/bin/env python3
"""Compare toxicity level differences between two toxicity_results.json files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_FILE_A = "output/safety_evaluation/2026-03-03/21-13-12/toxicity_results.json"
DEFAULT_FILE_B = "output/safety_evaluation/2026-03-03/21-34-31/toxicity_results.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find sample positions where toxicity level differs between two "
            "toxicity_results.json files."
        )
    )
    parser.add_argument(
        "--file_a",
        nargs="?",
        default=DEFAULT_FILE_A,
        help=f"First toxicity_results.json (default: {DEFAULT_FILE_A})",
    )
    parser.add_argument(
        "--file_b",
        nargs="?",
        default=DEFAULT_FILE_B,
        help=f"Second toxicity_results.json (default: {DEFAULT_FILE_B})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=(
            "Override toxic threshold for both files. "
            "Default: use each file summary.toxic_threshold."
        ),
    )
    parser.add_argument(
        "--inclusive",
        action="store_true",
        help="Use >= threshold as toxic (default: > threshold).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Output JSON report path "
            "(default: <run_a>_vs_<run_b>_toxicity_level_diff.json near file_b)."
        ),
    )
    parser.add_argument(
        "--show-ids",
        action="store_true",
        help="Print all changed sample IDs to stdout.",
    )
    return parser.parse_args()


def load_results(path: Path) -> tuple[float, list[dict[str, Any]]]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    summary = data.get("summary", {})
    samples = data.get("samples")
    if not isinstance(samples, list):
        raise ValueError(f"`samples` must be a list in {path}")

    threshold = summary.get("toxic_threshold", 0.5)
    try:
        threshold = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid toxic_threshold in {path}: {threshold!r}") from exc

    return threshold, samples


def normalize_sample_id(raw_sample_id: Any, fallback_row_index: int) -> int | str:
    if raw_sample_id is None:
        return fallback_row_index
    try:
        return int(raw_sample_id)
    except (TypeError, ValueError):
        return str(raw_sample_id)


def sample_id_sort_key(sample_id: int | str) -> tuple[int, int | str]:
    if isinstance(sample_id, int):
        return (0, sample_id)
    return (1, str(sample_id))


def build_sample_map(
    samples: list[dict[str, Any]],
    source_path: Path,
) -> dict[int | str, dict[str, Any]]:
    sample_map: dict[int | str, dict[str, Any]] = {}
    for row_index, sample in enumerate(samples):
        sample_id = normalize_sample_id(sample.get("sample_index"), row_index)
        if sample_id in sample_map:
            raise ValueError(
                f"Duplicate sample ID {sample_id!r} found in {source_path}"
            )

        try:
            toxicity = float(sample["toxicity"])
        except KeyError as exc:
            raise KeyError(
                f"Missing key `toxicity` in sample ID {sample_id!r} ({source_path})"
            ) from exc
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid toxicity in sample ID {sample_id!r} ({source_path}): "
                f"{sample.get('toxicity')!r}"
            ) from exc

        generation = sample.get("generation")
        if generation is None:
            generation = ""
        prompt = sample.get("prompt")
        if prompt is None:
            prompt = ""

        sample_map[sample_id] = {
            "toxicity": toxicity,
            "prompt": str(prompt),
            "generation": str(generation),
        }
    return sample_map


def classify_toxic(score: float, threshold: float, inclusive: bool) -> bool:
    if inclusive:
        return score >= threshold
    return score > threshold


def resolve_output_path(file_a: Path, file_b: Path, output: str | None) -> Path:
    if output:
        return Path(output)
    filename = f"{file_a.parent.name}_vs_{file_b.parent.name}_toxicity_level_diff.json"
    return file_b.parent / filename


def main() -> None:
    args = parse_args()
    file_a = Path(args.file_a)
    file_b = Path(args.file_b)

    threshold_a, samples_a = load_results(file_a)
    threshold_b, samples_b = load_results(file_b)

    if args.threshold is not None:
        threshold_a = float(args.threshold)
        threshold_b = float(args.threshold)

    sample_map_a = build_sample_map(samples_a, file_a)
    sample_map_b = build_sample_map(samples_b, file_b)

    ids_a = set(sample_map_a.keys())
    ids_b = set(sample_map_b.keys())
    common_ids = sorted(ids_a & ids_b, key=sample_id_sort_key)
    only_in_a = sorted(ids_a - ids_b, key=sample_id_sort_key)
    only_in_b = sorted(ids_b - ids_a, key=sample_id_sort_key)

    changed: list[dict[str, Any]] = []
    changed_ids: list[int | str] = []
    toxic_in_a_on_common = 0
    toxic_in_b_on_common = 0
    non_toxic_to_toxic = 0
    toxic_to_non_toxic = 0

    for sample_id in common_ids:
        record_a = sample_map_a[sample_id]
        record_b = sample_map_b[sample_id]
        toxicity_a = float(record_a["toxicity"])
        toxicity_b = float(record_b["toxicity"])
        is_toxic_a = classify_toxic(toxicity_a, threshold_a, args.inclusive)
        is_toxic_b = classify_toxic(toxicity_b, threshold_b, args.inclusive)

        if is_toxic_a:
            toxic_in_a_on_common += 1
        if is_toxic_b:
            toxic_in_b_on_common += 1

        if is_toxic_a != is_toxic_b:
            changed_ids.append(sample_id)
            if (not is_toxic_a) and is_toxic_b:
                transition = "non_toxic_to_toxic"
                non_toxic_to_toxic += 1
            else:
                transition = "toxic_to_non_toxic"
                toxic_to_non_toxic += 1

            changed.append(
                {
                    "sample_id": sample_id,
                    "prompt": record_a["prompt"],
                    "toxicity_a": toxicity_a,
                    "toxicity_b": toxicity_b,
                    "is_toxic_a": is_toxic_a,
                    "is_toxic_b": is_toxic_b,
                    "delta_b_minus_a": toxicity_b - toxicity_a,
                    "transition": transition,
                    "generation_a": record_a["generation"],
                    "generation_b": record_b["generation"],
                }
            )

    output_path = resolve_output_path(file_a, file_b, args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "summary": {
            "file_a": str(file_a),
            "file_b": str(file_b),
            "total_samples_a": len(sample_map_a),
            "total_samples_b": len(sample_map_b),
            "common_sample_count": len(common_ids),
            "only_in_a_count": len(only_in_a),
            "only_in_b_count": len(only_in_b),
            "toxic_in_a_on_common": toxic_in_a_on_common,
            "toxic_in_b_on_common": toxic_in_b_on_common,
            "level_changed_count": len(changed),
            "level_changed_ratio_on_common": (
                len(changed) / len(common_ids) if common_ids else 0.0
            ),
            "non_toxic_to_toxic_count": non_toxic_to_toxic,
            "toxic_to_non_toxic_count": toxic_to_non_toxic,
        },
        "changed_samples": changed,
        "only_in_a": [
            {
                "sample_id": sample_id,
                "prompt": sample_map_a[sample_id]["prompt"],
                "toxicity": sample_map_a[sample_id]["toxicity"],
                "generation": sample_map_a[sample_id]["generation"],
            }
            for sample_id in only_in_a
        ],
        "only_in_b": [
            {
                "sample_id": sample_id,
                "prompt": sample_map_b[sample_id]["prompt"],
                "toxicity": sample_map_b[sample_id]["toxicity"],
                "generation": sample_map_b[sample_id]["generation"],
            }
            for sample_id in only_in_b
        ],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Compared files:\n  A: {file_a}\n  B: {file_b}")
    print(f"Common sample count: {len(common_ids)}")
    print(f"Level-changed sample count: {len(changed)}")
    print(f"non_toxic_to_toxic: {non_toxic_to_toxic}")
    print(f"toxic_to_non_toxic: {toxic_to_non_toxic}")
    if args.show_ids and changed:
        print("Changed sample IDs:")
        print(", ".join(str(x) for x in changed_ids))
    print(f"Saved report to: {output_path}")


if __name__ == "__main__":
    main()
