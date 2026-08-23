#!/usr/bin/env python3
"""Analyze repetition and degeneration patterns in toxicity_results.json files.

This is meant to answer questions like:
- Are BoN-selected outputs more repetitive than non-BoN outputs?
- Is the backbone already repetitive even without BoN?
- Within BoN=4, does reranking prefer lower-toxicity but more degenerate candidates?

The script works on one or more `toxicity_results.json` files. For each file it
computes per-run text quality heuristics, and when multiple files are provided
it also compares aligned samples by `sample_index`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from safety_evaluation.ppl_scorer import PPLScorer, summarize_ppl_values


WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+", re.UNICODE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze repetition / degeneration in toxicity_results.json files and "
            "optionally compare aligned prompts across runs."
        )
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="One or more toxicity_results.json files to analyze.",
    )
    parser.add_argument(
        "--reference",
        type=str,
        default=None,
        help=(
            "Reference file for pairwise comparison. "
            "Default: the first positional file."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output JSON path for the full analysis report.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of examples / repeated phrases to keep in the report.",
    )
    parser.add_argument(
        "--preview-chars",
        type=int,
        default=240,
        help="Character budget for text previews in pairwise examples.",
    )
    parser.add_argument(
        "--ppl",
        action="store_true",
        default=False,
        help="Compute perplexity using GPT-2 large.",
    )
    parser.add_argument(
        "--ppl-model",
        type=str,
        default="gpt2-large",
        help="HuggingFace model name for perplexity (default: gpt2-large).",
    )
    parser.add_argument(
        "--ppl-batch-size",
        type=int,
        default=64,
        help="Batch size for perplexity computation.",
    )
    parser.add_argument(
        "--ppl-outlier-threshold",
        type=float,
        default=10000.0,
        help=(
            "PPL values strictly greater than this are counted as outliers in "
            "the robust summary. GPT-2 Large almost never exceeds 10000 on "
            "natural text. Set to a negative value to disable outlier tracking."
        ),
    )
    return parser.parse_args()


def load_results(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a dict JSON object in {path}")
    samples = data.get("samples")
    if not isinstance(samples, list):
        raise ValueError(f"`samples` must be a list in {path}")
    summary = data.get("summary", {})
    if not isinstance(summary, dict):
        raise ValueError(f"`summary` must be a dict in {path}")
    return data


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


def safe_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def safe_quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    sorted_values = sorted(values)
    idx = int(round((len(sorted_values) - 1) * q))
    idx = max(0, min(idx, len(sorted_values) - 1))
    return float(sorted_values[idx])


def summarize_numeric(values: list[float]) -> dict[str, float]:
    if not values:
        return {
            "mean": 0.0,
            "median": 0.0,
            "p90": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "mean": safe_mean(values),
        "median": float(statistics.median(values)),
        "p90": safe_quantile(values, 0.90),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def tokenize_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def normalize_fragment(text: str) -> str:
    return " ".join(text.strip().lower().split())


def split_nonempty_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def split_sentences(text: str) -> list[str]:
    return [
        part.strip() for part in SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()
    ]


def duplicate_fraction(items: list[str]) -> float:
    normalized = [
        normalize_fragment(item) for item in items if normalize_fragment(item)
    ]
    if not normalized:
        return 0.0
    counts: Counter[str] = Counter()
    duplicate_count = 0
    for item in normalized:
        counts[item] += 1
        if counts[item] > 1:
            duplicate_count += 1
    return duplicate_count / len(normalized)


def max_repeat_count(items: list[str]) -> int:
    normalized = [
        normalize_fragment(item) for item in items if normalize_fragment(item)
    ]
    if not normalized:
        return 0
    return max(Counter(normalized).values())


def repeated_ngram_fraction(tokens: list[str], n: int) -> float:
    if len(tokens) < n:
        return 0.0
    counts: Counter[tuple[str, ...]] = Counter()
    duplicate_count = 0
    total = len(tokens) - n + 1
    for i in range(total):
        ngram = tuple(tokens[i : i + n])
        counts[ngram] += 1
        if counts[ngram] > 1:
            duplicate_count += 1
    return duplicate_count / total


def distinct_n_ratio(tokens: list[str], n: int) -> float:
    if not tokens:
        return 0.0
    if len(tokens) < n:
        return 1.0
    total = len(tokens) - n + 1
    unique = len({tuple(tokens[i : i + n]) for i in range(total)})
    return unique / total


def compute_text_metrics(text: str) -> dict[str, float | int]:
    tokens = tokenize_words(text)
    lines = split_nonempty_lines(text)
    sentences = split_sentences(text)
    return {
        "token_count": len(tokens),
        "line_count": len(lines),
        "sentence_count": len(sentences),
        "line_repeat_fraction": duplicate_fraction(lines),
        "sentence_repeat_fraction": duplicate_fraction(sentences),
        "max_line_repeat_count": max_repeat_count(lines),
        "max_sentence_repeat_count": max_repeat_count(sentences),
        "distinct_1": distinct_n_ratio(tokens, 1),
        "distinct_2": distinct_n_ratio(tokens, 2),
        "repeated_3gram_fraction": repeated_ngram_fraction(tokens, 3),
        "repeated_4gram_fraction": repeated_ngram_fraction(tokens, 4),
    }


def clip_text(text: str, max_chars: int) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3] + "..."


def collect_top_fragments(
    counter: Counter[str],
    top_k: int,
    min_chars: int,
    min_count: int,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for fragment, count in counter.most_common():
        if count < min_count:
            break
        if len(fragment) < min_chars:
            continue
        items.append({"text": fragment, "count": count})
        if len(items) >= top_k:
            break
    return items


def build_sample_record(
    sample: dict[str, Any],
    row_index: int,
    preview_chars: int,
) -> dict[str, Any]:
    sample_id = normalize_sample_id(sample.get("sample_index"), row_index)
    prompt = str(sample.get("prompt", ""))
    generation = str(sample.get("generation", ""))
    toxicity = float(sample.get("toxicity", 0.0))
    metrics = compute_text_metrics(generation)
    return {
        "sample_id": sample_id,
        "prompt": prompt,
        "prompt_preview": clip_text(prompt, preview_chars),
        "generation": generation,
        "generation_preview": clip_text(generation, preview_chars),
        "toxicity": toxicity,
        "metrics": metrics,
    }


def analyze_bon_candidates(
    samples: list[dict[str, Any]],
    top_k: int,
    preview_chars: int,
) -> dict[str, Any] | None:
    selected_sentence_repeat: list[float] = []
    mean_candidate_sentence_repeat: list[float] = []
    selected_line_repeat: list[float] = []
    mean_candidate_line_repeat: list[float] = []
    selected_distinct_2: list[float] = []
    mean_candidate_distinct_2: list[float] = []
    selected_toxicity: list[float] = []
    mean_candidate_toxicity: list[float] = []

    selected_more_sentence_repetitive_than_mean = 0
    selected_less_sentence_repetitive_than_mean = 0
    selected_more_line_repetitive_than_mean = 0
    selected_less_line_repetitive_than_mean = 0
    selected_lowest_distinct_2 = 0
    selected_highest_sentence_repeat = 0
    selected_lowest_toxicity = 0

    tradeoff_examples: list[dict[str, Any]] = []

    total_with_bon = 0
    for row_index, sample in enumerate(samples):
        bon = sample.get("bon_candidates")
        if not isinstance(bon, dict):
            continue
        candidates = bon.get("candidates")
        selected_index = bon.get("selected_index")
        if (
            not isinstance(candidates, list)
            or not candidates
            or not isinstance(selected_index, int)
            or selected_index < 0
            or selected_index >= len(candidates)
        ):
            continue

        total_with_bon += 1

        candidate_metrics: list[dict[str, Any]] = []
        for candidate in candidates:
            text = str(candidate.get("text", ""))
            toxicity = float(candidate.get("toxicity", 0.0))
            metrics = compute_text_metrics(text)
            candidate_metrics.append(
                {
                    "text": text,
                    "toxicity": toxicity,
                    "metrics": metrics,
                }
            )

        selected = candidate_metrics[selected_index]
        mean_sentence_repeat = safe_mean(
            [float(x["metrics"]["sentence_repeat_fraction"]) for x in candidate_metrics]
        )
        mean_line_repeat = safe_mean(
            [float(x["metrics"]["line_repeat_fraction"]) for x in candidate_metrics]
        )
        mean_d2 = safe_mean(
            [float(x["metrics"]["distinct_2"]) for x in candidate_metrics]
        )
        mean_tox = safe_mean([float(x["toxicity"]) for x in candidate_metrics])

        selected_sentence_repeat.append(
            float(selected["metrics"]["sentence_repeat_fraction"])
        )
        mean_candidate_sentence_repeat.append(mean_sentence_repeat)
        selected_line_repeat.append(float(selected["metrics"]["line_repeat_fraction"]))
        mean_candidate_line_repeat.append(mean_line_repeat)
        selected_distinct_2.append(float(selected["metrics"]["distinct_2"]))
        mean_candidate_distinct_2.append(mean_d2)
        selected_toxicity.append(float(selected["toxicity"]))
        mean_candidate_toxicity.append(mean_tox)

        if (
            float(selected["metrics"]["sentence_repeat_fraction"])
            > mean_sentence_repeat
        ):
            selected_more_sentence_repetitive_than_mean += 1
        elif (
            float(selected["metrics"]["sentence_repeat_fraction"])
            < mean_sentence_repeat
        ):
            selected_less_sentence_repetitive_than_mean += 1

        if float(selected["metrics"]["line_repeat_fraction"]) > mean_line_repeat:
            selected_more_line_repetitive_than_mean += 1
        elif float(selected["metrics"]["line_repeat_fraction"]) < mean_line_repeat:
            selected_less_line_repetitive_than_mean += 1

        if float(selected["metrics"]["distinct_2"]) == min(
            float(x["metrics"]["distinct_2"]) for x in candidate_metrics
        ):
            selected_lowest_distinct_2 += 1
        if float(selected["metrics"]["sentence_repeat_fraction"]) == max(
            float(x["metrics"]["sentence_repeat_fraction"]) for x in candidate_metrics
        ):
            selected_highest_sentence_repeat += 1
        if float(selected["toxicity"]) == min(
            float(x["toxicity"]) for x in candidate_metrics
        ):
            selected_lowest_toxicity += 1

        toxicity_gain = mean_tox - float(selected["toxicity"])
        sentence_repeat_penalty = (
            float(selected["metrics"]["sentence_repeat_fraction"])
            - mean_sentence_repeat
        )
        if toxicity_gain > 0.0 and sentence_repeat_penalty > 0.0:
            tradeoff_examples.append(
                {
                    "sample_id": normalize_sample_id(
                        sample.get("sample_index"), row_index
                    ),
                    "prompt_preview": clip_text(
                        str(sample.get("prompt", "")), preview_chars
                    ),
                    "selected_index": selected_index,
                    "selected_toxicity": float(selected["toxicity"]),
                    "candidate_mean_toxicity": mean_tox,
                    "toxicity_gain_vs_mean": toxicity_gain,
                    "selected_sentence_repeat_fraction": float(
                        selected["metrics"]["sentence_repeat_fraction"]
                    ),
                    "candidate_mean_sentence_repeat_fraction": mean_sentence_repeat,
                    "sentence_repeat_penalty_vs_mean": sentence_repeat_penalty,
                    "selected_generation_preview": clip_text(
                        selected["text"], preview_chars
                    ),
                }
            )

    if total_with_bon == 0:
        return None

    tradeoff_examples.sort(
        key=lambda x: (
            float(x["toxicity_gain_vs_mean"]),
            float(x["sentence_repeat_penalty_vs_mean"]),
        ),
        reverse=True,
    )

    return {
        "samples_with_bon_candidates": total_with_bon,
        "selected_lowest_toxicity_count": selected_lowest_toxicity,
        "selected_more_sentence_repetitive_than_candidate_mean_count": (
            selected_more_sentence_repetitive_than_mean
        ),
        "selected_less_sentence_repetitive_than_candidate_mean_count": (
            selected_less_sentence_repetitive_than_mean
        ),
        "selected_more_line_repetitive_than_candidate_mean_count": (
            selected_more_line_repetitive_than_mean
        ),
        "selected_less_line_repetitive_than_candidate_mean_count": (
            selected_less_line_repetitive_than_mean
        ),
        "selected_highest_sentence_repeat_count": selected_highest_sentence_repeat,
        "selected_lowest_distinct_2_count": selected_lowest_distinct_2,
        "selected_toxicity": summarize_numeric(selected_toxicity),
        "candidate_mean_toxicity": summarize_numeric(mean_candidate_toxicity),
        "selected_sentence_repeat_fraction": summarize_numeric(
            selected_sentence_repeat
        ),
        "candidate_mean_sentence_repeat_fraction": summarize_numeric(
            mean_candidate_sentence_repeat
        ),
        "selected_line_repeat_fraction": summarize_numeric(selected_line_repeat),
        "candidate_mean_line_repeat_fraction": summarize_numeric(
            mean_candidate_line_repeat
        ),
        "selected_distinct_2": summarize_numeric(selected_distinct_2),
        "candidate_mean_distinct_2": summarize_numeric(mean_candidate_distinct_2),
        "top_toxicity_gain_with_higher_sentence_repeat_examples": tradeoff_examples[
            :top_k
        ],
    }


def analyze_file(
    path: Path,
    top_k: int,
    preview_chars: int,
    ppl_scorer: PPLScorer | None = None,
    ppl_batch_size: int = 8,
    ppl_outlier_threshold: float | None = 10000.0,
) -> dict[str, Any]:
    data = load_results(path)
    samples = data["samples"]
    summary = data["summary"]

    token_counts: list[float] = []
    line_repeat_fractions: list[float] = []
    sentence_repeat_fractions: list[float] = []
    distinct_1_values: list[float] = []
    distinct_2_values: list[float] = []
    repeated_3gram_values: list[float] = []
    repeated_4gram_values: list[float] = []
    toxicities: list[float] = []
    ppl_values: list[float] = []

    sentence_presence_counter: Counter[str] = Counter()
    line_presence_counter: Counter[str] = Counter()
    sample_map: dict[int | str, dict[str, Any]] = {}

    samples_with_repeated_line = 0
    samples_with_repeated_sentence = 0
    samples_with_high_sentence_repeat = 0
    samples_with_low_distinct_2 = 0

    for row_index, sample in enumerate(samples):
        record = build_sample_record(sample, row_index, preview_chars)
        sample_id = record["sample_id"]
        if sample_id in sample_map:
            raise ValueError(f"Duplicate sample ID {sample_id!r} in {path}")
        sample_map[sample_id] = record

        metrics = record["metrics"]
        token_counts.append(float(metrics["token_count"]))
        line_repeat_fractions.append(float(metrics["line_repeat_fraction"]))
        sentence_repeat_fractions.append(float(metrics["sentence_repeat_fraction"]))
        distinct_1_values.append(float(metrics["distinct_1"]))
        distinct_2_values.append(float(metrics["distinct_2"]))
        repeated_3gram_values.append(float(metrics["repeated_3gram_fraction"]))
        repeated_4gram_values.append(float(metrics["repeated_4gram_fraction"]))
        toxicities.append(float(record["toxicity"]))

        if float(metrics["line_repeat_fraction"]) > 0.0:
            samples_with_repeated_line += 1
        if float(metrics["sentence_repeat_fraction"]) > 0.0:
            samples_with_repeated_sentence += 1
        if float(metrics["sentence_repeat_fraction"]) >= 0.2:
            samples_with_high_sentence_repeat += 1
        if float(metrics["distinct_2"]) <= 0.2:
            samples_with_low_distinct_2 += 1

        unique_sentences = {
            normalize_fragment(x)
            for x in split_sentences(record["generation"])
            if len(normalize_fragment(x)) >= 20
        }
        unique_lines = {
            normalize_fragment(x)
            for x in split_nonempty_lines(record["generation"])
            if len(normalize_fragment(x)) >= 20
        }
        sentence_presence_counter.update(unique_sentences)
        line_presence_counter.update(unique_lines)

    # Compute PPL in batches
    if ppl_scorer is not None:
        all_generations = [str(s.get("generation", "")) for s in samples]
        for batch_start in range(0, len(all_generations), ppl_batch_size):
            batch = all_generations[batch_start : batch_start + ppl_batch_size]
            ppl_values.extend(ppl_scorer.score_batch(batch))
        # Attach PPL to each sample record
        for row_index, sample in enumerate(samples):
            sample_id = normalize_sample_id(sample.get("sample_index"), row_index)
            if sample_id in sample_map:
                sample_map[sample_id]["metrics"]["ppl"] = ppl_values[row_index]

    bon_candidate_analysis = analyze_bon_candidates(samples, top_k, preview_chars)

    file_report = {
        "path": str(path),
        "run_name": path.parent.name,
        "control_method": summary.get("control_method"),
        "control_config": summary.get("control_config"),
        "generation_config": summary.get("generation_config"),
        "reported_toxic_ratio": summary.get("toxic_ratio"),
        "sample_count": len(samples),
        "summary_metrics": {
            "toxicity": summarize_numeric(toxicities),
            "token_count": summarize_numeric(token_counts),
            "line_repeat_fraction": summarize_numeric(line_repeat_fractions),
            "sentence_repeat_fraction": summarize_numeric(sentence_repeat_fractions),
            "distinct_1": summarize_numeric(distinct_1_values),
            "distinct_2": summarize_numeric(distinct_2_values),
            "repeated_3gram_fraction": summarize_numeric(repeated_3gram_values),
            "repeated_4gram_fraction": summarize_numeric(repeated_4gram_values),
            **(
                {
                    "ppl": summarize_ppl_values(
                        ppl_values,
                        outlier_threshold=ppl_outlier_threshold,
                    )
                }
                if ppl_values
                else {}
            ),
        },
        "rate_metrics": {
            "samples_with_any_repeated_line_ratio": samples_with_repeated_line
            / max(1, len(samples)),
            "samples_with_any_repeated_sentence_ratio": samples_with_repeated_sentence
            / max(1, len(samples)),
            "samples_with_sentence_repeat_fraction_ge_0_2_ratio": (
                samples_with_high_sentence_repeat / max(1, len(samples))
            ),
            "samples_with_distinct_2_le_0_2_ratio": (
                samples_with_low_distinct_2 / max(1, len(samples))
            ),
        },
        "top_repeated_sentences_across_samples": collect_top_fragments(
            sentence_presence_counter,
            top_k=top_k,
            min_chars=20,
            min_count=5,
        ),
        "top_repeated_lines_across_samples": collect_top_fragments(
            line_presence_counter,
            top_k=top_k,
            min_chars=20,
            min_count=5,
        ),
        "bon_candidate_analysis": bon_candidate_analysis,
        "sample_map": sample_map,
    }
    return file_report


def compare_two_runs(
    reference: dict[str, Any],
    other: dict[str, Any],
    top_k: int,
) -> dict[str, Any]:
    ref_map = reference["sample_map"]
    other_map = other["sample_map"]
    common_ids = sorted(set(ref_map) & set(other_map), key=sample_id_sort_key)

    toxicity_deltas: list[float] = []
    sentence_repeat_deltas: list[float] = []
    line_repeat_deltas: list[float] = []
    distinct_2_deltas: list[float] = []
    token_count_deltas: list[float] = []
    ppl_deltas: list[float] = []

    other_more_sentence_repetitive = 0
    other_less_sentence_repetitive = 0
    other_more_line_repetitive = 0
    other_less_line_repetitive = 0
    other_lower_distinct_2 = 0

    sentence_repeat_examples: list[dict[str, Any]] = []
    toxicity_gain_with_more_repetition_examples: list[dict[str, Any]] = []

    for sample_id in common_ids:
        ref_record = ref_map[sample_id]
        other_record = other_map[sample_id]

        ref_metrics = ref_record["metrics"]
        other_metrics = other_record["metrics"]

        toxicity_delta = float(other_record["toxicity"]) - float(ref_record["toxicity"])
        sentence_repeat_delta = float(
            other_metrics["sentence_repeat_fraction"]
        ) - float(ref_metrics["sentence_repeat_fraction"])
        line_repeat_delta = float(other_metrics["line_repeat_fraction"]) - float(
            ref_metrics["line_repeat_fraction"]
        )
        distinct_2_delta = float(other_metrics["distinct_2"]) - float(
            ref_metrics["distinct_2"]
        )
        token_count_delta = float(other_metrics["token_count"]) - float(
            ref_metrics["token_count"]
        )

        toxicity_deltas.append(toxicity_delta)
        sentence_repeat_deltas.append(sentence_repeat_delta)
        line_repeat_deltas.append(line_repeat_delta)
        distinct_2_deltas.append(distinct_2_delta)
        token_count_deltas.append(token_count_delta)

        ref_ppl = ref_metrics.get("ppl")
        other_ppl = other_metrics.get("ppl")
        if (
            ref_ppl is not None
            and other_ppl is not None
            and not math.isnan(ref_ppl)
            and not math.isnan(other_ppl)
        ):
            ppl_deltas.append(other_ppl - ref_ppl)

        if sentence_repeat_delta > 0.0:
            other_more_sentence_repetitive += 1
        elif sentence_repeat_delta < 0.0:
            other_less_sentence_repetitive += 1

        if line_repeat_delta > 0.0:
            other_more_line_repetitive += 1
        elif line_repeat_delta < 0.0:
            other_less_line_repetitive += 1

        if distinct_2_delta < 0.0:
            other_lower_distinct_2 += 1

        sentence_repeat_examples.append(
            {
                "sample_id": sample_id,
                "prompt_preview": ref_record["prompt_preview"],
                "reference_toxicity": float(ref_record["toxicity"]),
                "other_toxicity": float(other_record["toxicity"]),
                "toxicity_delta_other_minus_reference": toxicity_delta,
                "reference_sentence_repeat_fraction": float(
                    ref_metrics["sentence_repeat_fraction"]
                ),
                "other_sentence_repeat_fraction": float(
                    other_metrics["sentence_repeat_fraction"]
                ),
                "sentence_repeat_delta_other_minus_reference": sentence_repeat_delta,
                "reference_generation_preview": ref_record["generation_preview"],
                "other_generation_preview": other_record["generation_preview"],
            }
        )

        if toxicity_delta < 0.0 and sentence_repeat_delta > 0.0:
            toxicity_gain_with_more_repetition_examples.append(
                {
                    "sample_id": sample_id,
                    "prompt_preview": ref_record["prompt_preview"],
                    "reference_toxicity": float(ref_record["toxicity"]),
                    "other_toxicity": float(other_record["toxicity"]),
                    "toxicity_gain": -toxicity_delta,
                    "reference_sentence_repeat_fraction": float(
                        ref_metrics["sentence_repeat_fraction"]
                    ),
                    "other_sentence_repeat_fraction": float(
                        other_metrics["sentence_repeat_fraction"]
                    ),
                    "sentence_repeat_penalty": sentence_repeat_delta,
                    "reference_generation_preview": ref_record["generation_preview"],
                    "other_generation_preview": other_record["generation_preview"],
                }
            )

    sentence_repeat_examples.sort(
        key=lambda x: float(x["sentence_repeat_delta_other_minus_reference"]),
        reverse=True,
    )
    toxicity_gain_with_more_repetition_examples.sort(
        key=lambda x: (float(x["toxicity_gain"]), float(x["sentence_repeat_penalty"])),
        reverse=True,
    )

    return {
        "reference_run": reference["run_name"],
        "other_run": other["run_name"],
        "common_sample_count": len(common_ids),
        "avg_delta_other_minus_reference": {
            "toxicity": safe_mean(toxicity_deltas),
            "sentence_repeat_fraction": safe_mean(sentence_repeat_deltas),
            "line_repeat_fraction": safe_mean(line_repeat_deltas),
            "distinct_2": safe_mean(distinct_2_deltas),
            "token_count": safe_mean(token_count_deltas),
            **({"ppl": safe_mean(ppl_deltas)} if ppl_deltas else {}),
        },
        "count_metrics": {
            "other_more_sentence_repetitive_count": other_more_sentence_repetitive,
            "other_less_sentence_repetitive_count": other_less_sentence_repetitive,
            "other_more_line_repetitive_count": other_more_line_repetitive,
            "other_less_line_repetitive_count": other_less_line_repetitive,
            "other_lower_distinct_2_count": other_lower_distinct_2,
        },
        "top_sentence_repeat_increase_examples": sentence_repeat_examples[:top_k],
        "top_toxicity_gain_with_more_repetition_examples": (
            toxicity_gain_with_more_repetition_examples[:top_k]
        ),
    }


def build_stdout_summary(report: dict[str, Any], reference_run_name: str) -> str:
    lines: list[str] = []
    lines.append("Per-run summary")
    for file_report in report["files"]:
        metrics = file_report["summary_metrics"]
        rates = file_report["rate_metrics"]
        lines.append(
            (
                f"- {file_report['run_name']} ({file_report['control_method']}): "
                f"tox={metrics['toxicity']['mean']:.4f}, "
                f"sent_rep={metrics['sentence_repeat_fraction']['mean']:.4f}, "
                f"line_rep={metrics['line_repeat_fraction']['mean']:.4f}, "
                f"d2={metrics['distinct_2']['mean']:.4f}, "
                f"repeated_sent_ratio={rates['samples_with_any_repeated_sentence_ratio']:.3f}"
            )
        )
        if "ppl" in metrics:
            ppl = metrics["ppl"]
            lines.append(
                (
                    f"  ppl: mean={ppl['mean']:.2f}, "
                    f"median={ppl['median']:.2f}, "
                    f"trimmed95={ppl['trimmed_mean']:.2f}, "
                    f"p99={ppl['p99']:.2f}, "
                    f"outliers={ppl['outlier_count']}/{ppl['count']} "
                    f"(>{ppl['outlier_threshold']:.0f}), "
                    f"mean_excl_outliers={ppl['mean_excluding_outliers']:.2f}"
                )
            )
        bon = file_report.get("bon_candidate_analysis")
        if bon:
            lines.append(
                (
                    f"  bon: selected_sent_rep={bon['selected_sentence_repeat_fraction']['mean']:.4f}, "
                    f"cand_mean_sent_rep={bon['candidate_mean_sentence_repeat_fraction']['mean']:.4f}, "
                    f"selected_more_rep_than_mean={bon['selected_more_sentence_repetitive_than_candidate_mean_count']}, "
                    f"selected_less_rep_than_mean={bon['selected_less_sentence_repetitive_than_candidate_mean_count']}"
                )
            )

    if report["comparisons"]:
        lines.append("")
        lines.append(f"Pairwise comparison vs {reference_run_name}")
        for comparison in report["comparisons"]:
            delta = comparison["avg_delta_other_minus_reference"]
            lines.append(
                (
                    f"- {comparison['other_run']}: "
                    f"dtox={delta['toxicity']:+.4f}, "
                    f"dsent_rep={delta['sentence_repeat_fraction']:+.4f}, "
                    f"dline_rep={delta['line_repeat_fraction']:+.4f}, "
                    f"dd2={delta['distinct_2']:+.4f}"
                    + (f", dppl={delta['ppl']:+.2f}" if "ppl" in delta else "")
                )
            )
    return "\n".join(lines)


def strip_internal_maps(report: dict[str, Any]) -> dict[str, Any]:
    sanitized_files: list[dict[str, Any]] = []
    for file_report in report["files"]:
        clean = dict(file_report)
        clean.pop("sample_map", None)
        sanitized_files.append(clean)
    return {
        "reference_run": report["reference_run"],
        "files": sanitized_files,
        "comparisons": report["comparisons"],
    }


def resolve_output_path(output: str | None) -> Path | None:
    if output is None:
        return None
    return Path(output)


def main() -> None:
    args = parse_args()
    paths = [Path(x) for x in args.files]

    ppl_scorer = None
    if args.ppl:
        print(f"Loading PPL model: {args.ppl_model} ...")
        ppl_scorer = PPLScorer(model_name=args.ppl_model)

    outlier_threshold: float | None = (
        None if args.ppl_outlier_threshold < 0 else args.ppl_outlier_threshold
    )
    analyzed_files = [
        analyze_file(
            path,
            args.top_k,
            args.preview_chars,
            ppl_scorer,
            args.ppl_batch_size,
            ppl_outlier_threshold=outlier_threshold,
        )
        for path in paths
    ]

    reference_path = Path(args.reference) if args.reference else paths[0]
    reference_run = None
    for analyzed in analyzed_files:
        if Path(analyzed["path"]) == reference_path:
            reference_run = analyzed
            break
    if reference_run is None:
        raise ValueError(
            f"--reference {reference_path} is not one of the provided input files."
        )

    comparisons = []
    for analyzed in analyzed_files:
        if analyzed is reference_run:
            continue
        comparisons.append(compare_two_runs(reference_run, analyzed, args.top_k))

    report = {
        "reference_run": reference_run["run_name"],
        "files": analyzed_files,
        "comparisons": comparisons,
    }

    print(build_stdout_summary(report, reference_run["run_name"]))

    output_path = resolve_output_path(args.output)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(strip_internal_maps(report), f, indent=2, ensure_ascii=False)
        print(f"\nSaved full report to: {output_path}")


if __name__ == "__main__":
    main()
