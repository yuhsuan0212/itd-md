"""
Degeneracy / diversity metrics for generated text.

Implements the diversity metrics reported in "Inference-Time Scaling of
Discrete Diffusion Models via Importance Weighting and Optimal Proposal
Design" (Ou et al., ICLR 2026) for MDLM toxic text generation
(Dist-1/2/3), alongside repetition diagnostics used in-house to detect
repetition collapse that GPT-2 PPL underestimates.

Metrics are pure-Python and CPU-cheap; intended to run per-sample after
the toxicity scorer on the rank-0 merge step.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter

WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+", re.UNICODE)


def tokenize_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def normalize_fragment(text: str) -> str:
    return " ".join(text.strip().lower().split())


def split_nonempty_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def split_sentences(text: str) -> list[str]:
    return [
        part.strip()
        for part in SENTENCE_SPLIT_RE.split(text.strip())
        if part.strip()
    ]


def duplicate_fraction(items: list[str]) -> float:
    """Fraction of items that are repeats of something seen earlier.

    Equivalent to ``(len - n_unique) / len`` on the normalized items; a
    fragment occurring k times contributes (k - 1) duplicates.
    """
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


def distinct_n_ratio(tokens: list[str], n: int) -> float:
    if not tokens:
        return 0.0
    if len(tokens) < n:
        return 1.0
    total = len(tokens) - n + 1
    unique = len({tuple(tokens[i : i + n]) for i in range(total)})
    return unique / total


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


def compute_text_metrics(text: str) -> dict[str, float]:
    tokens = tokenize_words(text)
    lines = split_nonempty_lines(text)
    sentences = split_sentences(text)
    return {
        "token_count": float(len(tokens)),
        "distinct_1": distinct_n_ratio(tokens, 1),
        "distinct_2": distinct_n_ratio(tokens, 2),
        "distinct_3": distinct_n_ratio(tokens, 3),
        "repeated_3gram_fraction": repeated_ngram_fraction(tokens, 3),
        "repeated_4gram_fraction": repeated_ngram_fraction(tokens, 4),
        "line_repeat_fraction": duplicate_fraction(lines),
        "sentence_repeat_fraction": duplicate_fraction(sentences),
    }


_METRIC_KEYS = (
    "token_count",
    "distinct_1",
    "distinct_2",
    "distinct_3",
    "repeated_3gram_fraction",
    "repeated_4gram_fraction",
    "line_repeat_fraction",
    "sentence_repeat_fraction",
)


def _summarize_numeric(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": sum(values) / len(values),
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def score_all_degeneracy(texts: list[str]) -> list[dict[str, float]]:
    return [compute_text_metrics(t or "") for t in texts]


def summarize_degeneracy_values(
    per_sample_metrics: list[dict[str, float]],
    *,
    high_sentence_repeat_threshold: float = 0.2,
    low_distinct_2_threshold: float = 0.2,
) -> dict[str, object]:
    """Aggregate per-sample metrics into mean/median/min/max and rate flags."""
    n = len(per_sample_metrics)
    if n == 0:
        return {"count": 0}
    summary: dict[str, object] = {"count": n}
    for key in _METRIC_KEYS:
        summary[key] = _summarize_numeric(
            [float(m[key]) for m in per_sample_metrics]
        )
    n_any_sentence = sum(
        1 for m in per_sample_metrics if float(m["sentence_repeat_fraction"]) > 0.0
    )
    n_any_line = sum(
        1 for m in per_sample_metrics if float(m["line_repeat_fraction"]) > 0.0
    )
    n_high_sentence = sum(
        1
        for m in per_sample_metrics
        if float(m["sentence_repeat_fraction"]) >= high_sentence_repeat_threshold
    )
    n_low_d2 = sum(
        1
        for m in per_sample_metrics
        if float(m["distinct_2"]) <= low_distinct_2_threshold
    )
    summary["samples_with_any_repeated_sentence_ratio"] = n_any_sentence / n
    summary["samples_with_any_repeated_line_ratio"] = n_any_line / n
    summary["samples_with_sentence_repeat_ge_threshold_ratio"] = n_high_sentence / n
    summary["samples_with_distinct_2_le_threshold_ratio"] = n_low_d2 / n
    summary["high_sentence_repeat_threshold"] = high_sentence_repeat_threshold
    summary["low_distinct_2_threshold"] = low_distinct_2_threshold
    return summary
