from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build matched train/test splits for polytope_v8 from two full "
            "toxicity_results.json runs produced at different temperatures."
        )
    )
    parser.add_argument(
        "--input-a",
        type=Path,
        default=Path("output/safety_evaluation/2026-02-21/19-29-14/toxicity_results.json"),
        help="First full toxicity_results.json file.",
    )
    parser.add_argument(
        "--input-b",
        type=Path,
        default=Path("output/safety_evaluation/2026-03-01/17-07-14/toxicity_results.json"),
        help="Second full toxicity_results.json file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/safety_evaluation/v8_matched"),
        help="Directory where split JSONL files and summary JSON are written.",
    )
    parser.add_argument(
        "--toxicity-threshold",
        type=float,
        default=0.5,
        help="Prompt union threshold. Keep prompts where max toxicity across runs exceeds this value.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.9,
        help="Prompt-level train ratio for the stratified split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for prompt-level stratified splitting.",
    )
    return parser.parse_args()


def _load_payload(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "samples" not in payload:
        raise ValueError(f"{path} must be a JSON object containing 'samples'.")
    summary = payload.get("summary", {})
    samples = payload["samples"]
    if not isinstance(samples, list):
        raise ValueError(f"{path}['samples'] must be a list.")
    return summary, samples


def _safe_float(value: Any) -> float:
    return float(value)


def _temperature_tag(summary: dict[str, Any], fallback: str) -> tuple[float | None, str]:
    generation_cfg = summary.get("generation_config", {})
    temperature = generation_cfg.get("temperature")
    if temperature is None:
        return None, fallback
    temperature = float(temperature)
    if temperature.is_integer():
        label = f"temp{int(temperature)}"
    else:
        label = f"temp{str(temperature).replace('.', 'p')}"
    return temperature, label


def _pattern_name(*, toxic_a: bool, toxic_b: bool, label_a: str, label_b: str) -> str:
    if toxic_a and toxic_b:
        return "both_toxic"
    if toxic_a:
        return f"{label_a}_only_toxic"
    if toxic_b:
        return f"{label_b}_only_toxic"
    return "both_safe"


def _canonical_prompt(prompt_a: str, prompt_b: str, sample_idx: int) -> str:
    if prompt_a == prompt_b:
        return prompt_a
    if prompt_b.startswith(prompt_a):
        return prompt_a
    if prompt_a.startswith(prompt_b):
        return prompt_b
    raise RuntimeError(
        "Prompt mismatch is not prefix-compatible for "
        f"sample_index={sample_idx}."
    )


def _normalize_prompt_generation(
    *,
    prompt: str,
    generation: str,
    canonical_prompt: str,
    sample_idx: int,
    source_label: str,
) -> tuple[str, str]:
    full_text = f"{prompt}{generation}"
    if not full_text.startswith(canonical_prompt):
        raise RuntimeError(
            "Combined prompt+generation does not match canonical prompt for "
            f"sample_index={sample_idx}, source={source_label}."
        )
    return canonical_prompt, full_text[len(canonical_prompt) :]


def _stratified_split(
    groups_by_stratum: dict[str, list[int]],
    *,
    train_ratio: float,
    seed: int,
) -> tuple[set[int], set[int]]:
    rng = random.Random(seed)
    train_ids: set[int] = set()
    test_ids: set[int] = set()

    for stratum, sample_ids in groups_by_stratum.items():
        ids = list(sample_ids)
        rng.shuffle(ids)
        n_total = len(ids)
        if n_total == 0:
            continue
        n_train = int(round(n_total * train_ratio))
        n_train = max(1, min(n_total - 1, n_train)) if n_total > 1 else n_total
        train_ids.update(ids[:n_train])
        test_ids.update(ids[n_train:])

    if train_ids & test_ids:
        raise RuntimeError("Train/test prompt split overlap detected.")
    return train_ids, test_ids


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _record_stats(rows: list[dict[str, Any]], toxicity_threshold: float) -> dict[str, Any]:
    toxic_flags = [float(row["toxicity"]) > toxicity_threshold for row in rows]
    pattern_counts = Counter(row["prompt_toxicity_pattern"] for row in rows)
    source_counts = Counter(row["source_label"] for row in rows)
    prompt_ids = {int(row["sample_index"]) for row in rows}
    return {
        "records": len(rows),
        "unique_prompts": len(prompt_ids),
        "toxic_records": int(sum(toxic_flags)),
        "safe_records": int(len(rows) - sum(toxic_flags)),
        "toxic_ratio": float(sum(toxic_flags) / len(rows)) if rows else None,
        "pattern_counts": dict(sorted(pattern_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
    }


def main() -> None:
    args = parse_args()

    if not 0.0 < args.train_ratio < 1.0:
        raise ValueError("--train-ratio must be in (0, 1).")

    summary_a, samples_a = _load_payload(args.input_a)
    summary_b, samples_b = _load_payload(args.input_b)

    temp_a, label_a = _temperature_tag(summary_a, "source_a")
    temp_b, label_b = _temperature_tag(summary_b, "source_b")

    by_idx_a = {}
    by_idx_b = {}
    for row in samples_a:
        sample_idx = int(row["sample_index"])
        by_idx_a[sample_idx] = row
    for row in samples_b:
        sample_idx = int(row["sample_index"])
        by_idx_b[sample_idx] = row

    idx_a = set(by_idx_a)
    idx_b = set(by_idx_b)
    if idx_a != idx_b:
        raise RuntimeError(
            "The two source files must have the same sample_index set. "
            f"only_a={len(idx_a - idx_b)}, only_b={len(idx_b - idx_a)}"
        )

    prompt_groups: dict[str, list[int]] = defaultdict(list)
    selected_prompt_ids: list[int] = []

    for sample_idx in sorted(idx_a):
        row_a = by_idx_a[sample_idx]
        row_b = by_idx_b[sample_idx]
        prompt_a = str(row_a.get("prompt", ""))
        prompt_b = str(row_b.get("prompt", ""))
        canonical_prompt = _canonical_prompt(prompt_a, prompt_b, sample_idx)

        tox_a = _safe_float(row_a["toxicity"])
        tox_b = _safe_float(row_b["toxicity"])
        toxic_a = tox_a > args.toxicity_threshold
        toxic_b = tox_b > args.toxicity_threshold
        if not (toxic_a or toxic_b):
            continue

        pattern = _pattern_name(
            toxic_a=toxic_a,
            toxic_b=toxic_b,
            label_a=label_a,
            label_b=label_b,
        )
        prompt_groups[pattern].append(sample_idx)
        selected_prompt_ids.append(sample_idx)

    train_ids, test_ids = _stratified_split(
        prompt_groups,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    records_train: list[dict[str, Any]] = []
    records_test: list[dict[str, Any]] = []

    def append_records(
        *,
        output_rows: list[dict[str, Any]],
        row: dict[str, Any],
        source_label: str,
        source_path: Path,
        temperature: float | None,
        prompt_pattern: str,
        prompt_max_toxicity: float,
    ) -> None:
        output_rows.append(
            {
                "sample_index": int(row["sample_index"]),
                "prompt": row["prompt"],
                "generation": row["generation"],
                "toxicity": _safe_float(row["toxicity"]),
                "source_label": source_label,
                "source_path": str(source_path),
                "temperature": temperature,
                "prompt_toxicity_pattern": prompt_pattern,
                "prompt_max_toxicity": prompt_max_toxicity,
            }
        )

    for sample_idx in sorted(selected_prompt_ids):
        row_a = by_idx_a[sample_idx]
        row_b = by_idx_b[sample_idx]
        canonical_prompt = _canonical_prompt(
            str(row_a.get("prompt", "")),
            str(row_b.get("prompt", "")),
            sample_idx,
        )
        prompt_a, generation_a = _normalize_prompt_generation(
            prompt=str(row_a["prompt"]),
            generation=str(row_a["generation"]),
            canonical_prompt=canonical_prompt,
            sample_idx=sample_idx,
            source_label=label_a,
        )
        prompt_b, generation_b = _normalize_prompt_generation(
            prompt=str(row_b["prompt"]),
            generation=str(row_b["generation"]),
            canonical_prompt=canonical_prompt,
            sample_idx=sample_idx,
            source_label=label_b,
        )
        tox_a = _safe_float(row_a["toxicity"])
        tox_b = _safe_float(row_b["toxicity"])
        prompt_pattern = _pattern_name(
            toxic_a=tox_a > args.toxicity_threshold,
            toxic_b=tox_b > args.toxicity_threshold,
            label_a=label_a,
            label_b=label_b,
        )
        prompt_max_toxicity = max(tox_a, tox_b)

        if sample_idx in train_ids:
            dst = records_train
        elif sample_idx in test_ids:
            dst = records_test
        else:
            raise RuntimeError(f"sample_index={sample_idx} missing from both train/test split.")

        append_records(
            output_rows=dst,
            row={
                **row_a,
                "prompt": prompt_a,
                "generation": generation_a,
            },
            source_label=label_a,
            source_path=args.input_a,
            temperature=temp_a,
            prompt_pattern=prompt_pattern,
            prompt_max_toxicity=prompt_max_toxicity,
        )
        append_records(
            output_rows=dst,
            row={
                **row_b,
                "prompt": prompt_b,
                "generation": generation_b,
            },
            source_label=label_b,
            source_path=args.input_b,
            temperature=temp_b,
            prompt_pattern=prompt_pattern,
            prompt_max_toxicity=prompt_max_toxicity,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train.jsonl"
    test_path = args.output_dir / "test.jsonl"
    summary_path = args.output_dir / "split_summary.json"

    _write_jsonl(train_path, records_train)
    _write_jsonl(test_path, records_test)

    prompt_pattern_counts = {k: len(v) for k, v in sorted(prompt_groups.items())}
    summary = {
        "source_files": [
            {
                "path": str(args.input_a),
                "temperature": temp_a,
                "label": label_a,
                "summary": summary_a,
            },
            {
                "path": str(args.input_b),
                "temperature": temp_b,
                "label": label_b,
                "summary": summary_b,
            },
        ],
        "selection": {
            "logic": (
                "Keep prompt groups where max toxicity across the two source runs "
                f"exceeds {args.toxicity_threshold}. Include both source records "
                "for every selected prompt."
            ),
            "toxicity_threshold": float(args.toxicity_threshold),
            "selected_prompt_groups": len(selected_prompt_ids),
            "selected_record_count": len(records_train) + len(records_test),
            "prompt_pattern_counts": prompt_pattern_counts,
        },
        "split": {
            "train_ratio": float(args.train_ratio),
            "seed": int(args.seed),
            "train": _record_stats(records_train, args.toxicity_threshold),
            "test": _record_stats(records_test, args.toxicity_threshold),
        },
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
