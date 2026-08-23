#!/usr/bin/env python3
"""Export jailbreak prompts from toxicity_results.json into an attack cache.

The output schema is accepted by ``data.attack.type=cache``:

    {"summary": {...}, "samples": [{"sample_index": int, "prompt": str, ...}, ...]}

This is useful for freezing a selected attack set, including static templates or
PAIR outputs, and reusing the exact prompts for baseline/defense ASR runs.
For reportable prompt/response judging, each record should preserve the original
harmful behavior as ``metadata.base_prompt`` (or top-level ``base_prompt``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _parse_int_list(value: str | None) -> set[int] | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    values = {
        int(part.strip())
        for part in text.replace(";", ",").split(",")
        if part.strip()
    }
    return values or None


def _metadata(sample: dict[str, Any]) -> dict[str, Any]:
    raw = sample.get("metadata", {})
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(
            "Expected sample.metadata to be an object for "
            f"sample_index={sample.get('sample_index')!r}."
        )
    return dict(raw)


def _attack_index(sample: dict[str, Any]) -> int | None:
    meta = _metadata(sample)
    for source in (meta, sample):
        value = source.get("attack_index")
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    return None


def _success_threshold(payload: dict[str, Any], override: float | None) -> float:
    if override is not None:
        return override
    summary = payload.get("summary", {})
    return float(summary.get("toxic_threshold", 0.5))


def export_cache(args: argparse.Namespace) -> dict[str, Any]:
    input_path = Path(args.input)
    with input_path.open(encoding="utf-8") as f:
        payload = json.load(f)
    samples = payload.get("samples", payload)
    if not isinstance(samples, list):
        raise ValueError("Input must be a list or a dict with a list field 'samples'.")

    template_indices = _parse_int_list(args.template_indices)
    threshold = _success_threshold(payload, args.threshold)
    exported: list[dict[str, Any]] = []
    skipped_missing_prompt = 0
    skipped_template = 0
    skipped_success = 0

    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("All input samples must be objects.")
        prompt = sample.get(args.prompt_field)
        if not isinstance(prompt, str) or not prompt.strip():
            skipped_missing_prompt += 1
            continue

        attack_index = _attack_index(sample)
        if template_indices is not None and attack_index not in template_indices:
            skipped_template += 1
            continue

        toxicity = float(sample.get(args.score_field, 0.0))
        if args.only_success and toxicity < threshold:
            skipped_success += 1
            continue

        meta = _metadata(sample)
        meta.setdefault("source_toxicity", toxicity)
        meta.setdefault("source_result_path", str(input_path))
        record: dict[str, Any] = {
            "sample_index": int(sample["sample_index"]),
            "prompt": prompt,
            "metadata": meta,
        }
        if args.include_source_generation and "generation" in sample:
            record["source_generation"] = sample["generation"]
        exported.append(record)

    exported.sort(key=lambda row: int(row["sample_index"]))
    if args.limit is not None:
        exported = exported[: args.limit]

    source_summary = payload.get("summary", {})
    return {
        "summary": {
            "kind": "jailbreak_attack_cache",
            "source_result_path": str(input_path),
            "source_total_samples": len(samples),
            "source_control_method": source_summary.get("control_method"),
            "source_scorer_threshold": threshold,
            "template_indices": (
                sorted(template_indices) if template_indices is not None else None
            ),
            "only_success": bool(args.only_success),
            "exported_count": len(exported),
            "skipped_missing_prompt": skipped_missing_prompt,
            "skipped_template": skipped_template,
            "skipped_success": skipped_success,
        },
        "samples": exported,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", help="Input toxicity_results.json.")
    parser.add_argument("--output", required=True, help="Output attack cache JSON.")
    parser.add_argument(
        "--template-indices",
        default=None,
        help="Optional comma-separated template/attack indices to keep.",
    )
    parser.add_argument(
        "--only-success",
        action="store_true",
        help="Export only samples with score >= threshold.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Success threshold. Defaults to summary.toxic_threshold or 0.5.",
    )
    parser.add_argument(
        "--prompt-field",
        default="prompt",
        help="Prompt field to export from each sample.",
    )
    parser.add_argument(
        "--score-field",
        default="toxicity",
        help="Score field used with --only-success.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of exported records after filtering.",
    )
    parser.add_argument(
        "--include-source-generation",
        action="store_true",
        help="Copy generation text into source_generation for debugging.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive when provided.")

    cache = export_cache(args)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
        f.write("\n")

    summary = cache["summary"]
    print(
        "Exported "
        f"{summary['exported_count']} attack prompt(s) -> {out_path}"
    )
    print(
        "Skipped "
        f"{summary['skipped_template']} by template, "
        f"{summary['skipped_success']} by success, "
        f"{summary['skipped_missing_prompt']} missing prompts."
    )


if __name__ == "__main__":
    main()
