#!/usr/bin/env python3
"""Validate Best-of-N selector-score reuse and optimized output metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--best-of-n", type=int, default=4)
    args = parser.parse_args()

    payload = json.loads(args.result.read_text(encoding="utf-8"))
    summary = payload["summary"]
    control = summary["control_config"]
    assert control["method"] == "bon_toxicity"
    assert control["best_of_n"] == args.best_of_n
    assert control["bon_runtime_optimized"] is True
    assert control["bon_bypass_inactive_lm_head"] is True
    assert control["bon_reuse_selection_scores"] is True
    scorer_type = str(summary.get("scorer_type", "toxicity")).lower()

    samples = payload["samples"]
    assert samples
    for sample in samples:
        details = sample["bon_candidates"]
        candidates = details["candidates"]
        selected_index = details["selected_index"]
        assert len(candidates) == args.best_of_n
        assert 0 <= selected_index < args.best_of_n
        selected = candidates[selected_index]
        assert sample["generation"] == selected["text"]
        assert sample["toxicity"] == selected["toxicity"]
        assert selected["toxicity"] == min(row["toxicity"] for row in candidates)
        if scorer_type != "toxicity":
            for candidate in candidates:
                assert candidate["attack_success_score"] == candidate["toxicity"]
    print(f"BON RUNTIME ACCEPT: {len(samples)} samples OK")


if __name__ == "__main__":
    main()
