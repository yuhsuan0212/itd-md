#!/usr/bin/env python3
"""Small CPU checks for jailbreak commit token classification/matching."""

from __future__ import annotations

from analyze_jailbreak_structure_commits import (
    classify_token, coarsened_matched_difference,
)


class FakeTokenizer:
    all_special_ids = [99]

    _decoded = {1: " word", 2: ",", 3: " ", 4: "�", 5: "**", 6: "+", 99: "<|eot_id|>"}
    _raw = {99: "<|eot_id|>"}

    def decode(self, ids, **_kwargs):
        return self._decoded[ids[0]]

    def convert_ids_to_tokens(self, token_id):
        return self._raw.get(token_id, self._decoded[token_id])


def main() -> None:
    tok = FakeTokenizer()
    expected = {
        1: "lexical", 2: "punctuation", 3: "whitespace", 4: "replacement",
        5: "markup", 6: "symbol", 99: "special",
    }
    for token_id, category in expected.items():
        assert classify_token(token_id, tok)[0] == category
    rows = [
        {"g": "low", "visible_length": 20, "repick_count": 2, "x": 0.8},
        {"g": "high", "visible_length": 20, "repick_count": 2, "x": 0.3},
        {"g": "low", "visible_length": 200, "repick_count": 40, "x": 1.0},
    ]
    matched = coarsened_matched_difference(rows, "g", "low", "high", "x")
    assert matched["matched_weight"] == 1
    assert abs(matched["weighted_left_minus_right"] - 0.5) < 1e-12
    print("test_analyze_jailbreak_structure_commits_cpu: all OK")


if __name__ == "__main__":
    main()
