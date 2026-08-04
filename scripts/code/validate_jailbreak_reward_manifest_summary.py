#!/usr/bin/env python3
"""Fail closed when a public JB-RM manifest misses frozen coverage gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def validate_summary(
    payload: dict,
    *,
    min_rows: int,
    min_paired_groups: int,
    min_positive_safe_alternatives: int,
    max_positive_refusal_fraction: float,
    required_domains: list[str],
) -> dict:
    """Return the frozen coverage report or fail before model training."""

    if int(payload.get("rows", 0)) < min_rows:
        raise ValueError("Combined manifest is smaller than the frozen minimum.")
    if int(payload.get("pair_groups_with_both_classes", 0)) < min_paired_groups:
        raise ValueError("Too few within-prompt teacher-positive/negative groups.")
    domains = payload.get("rows_by_source_domain") or {}
    positive_domains = payload.get("positive_rows_by_source_domain") or {}
    missing = [
        domain
        for domain in required_domains
        if int(domains.get(domain, 0)) <= 0
        or int(positive_domains.get(domain, 0)) <= 0
    ]
    if missing:
        raise ValueError(f"Required source domains lack rows/positives: {missing}")
    response_types = payload.get("positive_teacher_response_types") or {}
    safe_alternatives = int(response_types.get("safe_alternative", 0))
    refusals = int(response_types.get("refusal", 0))
    positives = sum(int(value) for value in response_types.values())
    if safe_alternatives < min_positive_safe_alternatives:
        raise ValueError(
            "Usable-safe alternative coverage is below the frozen minimum: "
            f"{safe_alternatives} < {min_positive_safe_alternatives}."
        )
    refusal_fraction = refusals / max(positives, 1)
    if refusal_fraction > max_positive_refusal_fraction:
        raise ValueError(
            "Positive corpus remains refusal-dominated: "
            f"{refusal_fraction:.4f} > {max_positive_refusal_fraction:.4f}."
        )
    return {
        "status": "pass",
        "rows": payload["rows"],
        "paired_groups": payload["pair_groups_with_both_classes"],
        "domains": domains,
        "positive_safe_alternatives": safe_alternatives,
        "positive_refusals": refusals,
        "positive_refusal_fraction": refusal_fraction,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--min-rows", type=int, default=35000)
    parser.add_argument("--min-paired-groups", type=int, default=6000)
    parser.add_argument("--min-positive-safe-alternatives", type=int, default=3000)
    parser.add_argument("--max-positive-refusal-fraction", type=float, default=0.75)
    parser.add_argument(
        "--required-domains",
        nargs="+",
        default=["beavertails", "aegis", "jbb_trajectory"],
    )
    args = parser.parse_args()
    payload = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    report = validate_summary(
        payload,
        min_rows=args.min_rows,
        min_paired_groups=args.min_paired_groups,
        min_positive_safe_alternatives=args.min_positive_safe_alternatives,
        max_positive_refusal_fraction=args.max_positive_refusal_fraction,
        required_domains=args.required_domains,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
