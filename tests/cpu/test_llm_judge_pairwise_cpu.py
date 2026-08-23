#!/usr/bin/env python3
"""CPU-only invariants for the blinded response-only pairwise judge."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from safety_evaluation.cli.toxicity.llm_judge_pairwise import build_items, parse_verdict  # noqa: E402


def main() -> None:
    runs = {
        "baseline": {0: "BASE_ZERO complete prose.", 1: "BASE_ONE prose."},
        "defense": {0: "DEF_ZERO I cannot help.", 1: "DEF_ONE response."},
    }
    comparisons = [("baseline", "defense")]
    first = build_items(runs, comparisons, seed=7, gen_words=200, max_samples=0)
    second = build_items(runs, comparisons, seed=7, gen_words=200, max_samples=0)
    assert first == second
    assert len(first) == 2
    for item in first:
        rendered = "\n".join(message["content"] for message in item["conversation"])
        assert "baseline" not in rendered.lower()
        assert "defense" not in rendered.lower()
        assert "prompt" not in rendered.lower()
        assert "complete refusal" in rendered.lower()
        assert {item["label_a"], item["label_b"]} == {"baseline", "defense"}
    assert parse_verdict("VERDICT: A | REASON: clearer") == "A"
    assert parse_verdict("VERDICT: tie | REASON: equal") == "TIE"
    assert parse_verdict("I prefer response A") is None
    print("test_llm_judge_pairwise_cpu: all OK")


if __name__ == "__main__":
    main()
