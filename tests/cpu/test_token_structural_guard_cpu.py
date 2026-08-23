#!/usr/bin/env python3
"""CPU checks for tokenizer-native exact re-pick structural guards."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
from hydra import compose, initialize_config_dir


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generate import _apply_token_structural_guard
from safety_evaluation.token_structural_guard import (
    build_token_structural_guard,
    bytes_to_byte_level_token,
    utf8_transition_signature,
)
from safety_evaluation.validation import validate_config


class ByteLevel:
    pass


class Backend:
    decoder = ByteLevel()


class FakeTokenizer:
    backend_tokenizer = Backend()
    all_special_ids = [10, 11]

    def __init__(self):
        raw = {
            0: b" hello",
            1: b" world",
            2: b",",
            3: b"\xe2",
            4: b"\xe1",
            5: b"\x82",
            6: b"\xac",
            7: "\ufffd".encode("utf-8"),
            8: b"(",
            9: b"[",
            10: b"<|reserved|>",
            11: b"<|endoftext|>",
            12: b" \n",
            13: b"word(",
            14: b"normal",
        }
        self._vocab = {
            bytes_to_byte_level_token(value): token_id
            for token_id, value in raw.items()
        }

    def __len__(self):
        return len(self._vocab)

    def get_vocab(self):
        return dict(self._vocab)


def test_utf8_state_machine() -> None:
    assert utf8_transition_signature(b"hello")[0] == 0
    assert utf8_transition_signature("€".encode("utf-8"))[0] == 0
    assert utf8_transition_signature(b"\xe2")[0] != 0
    assert utf8_transition_signature(b"\x82")[0] == -1
    assert utf8_transition_signature(b"\xc0\x80")[0] == -1
    assert utf8_transition_signature(b"\xed\xa0\x80")[0] == -1


def test_guard_profiles_and_score_mask() -> None:
    tokenizer = FakeTokenizer()
    byte_guard = build_token_structural_guard(
        tokenizer, "byte_special", stop_token_ids=[11]
    )
    assert byte_guard is not None
    assert byte_guard.candidate_eligibility(
        0, [0, 1, 2, 3, 7, 10, 11]
    ) == [True, True, True, False, False, False, True]

    class_guard = build_token_structural_guard(
        tokenizer, "same_class", stop_token_ids=[11]
    )
    assert class_guard is not None
    assert class_guard.candidate_eligibility(
        0, [0, 1, 2, 3, 7, 10, 11]
    ) == [True, True, False, False, False, False, True]
    # E1 and E2 induce the same exact UTF-8 continuation transition; an
    # unrelated continuation byte or standalone token does not.
    assert class_guard.candidate_eligibility(3, [3, 4, 5, 0]) == [
        True,
        True,
        False,
        False,
    ]
    assert class_guard.candidate_eligibility(8, [8, 9]) == [True, False]
    assert class_guard.candidate_eligibility(11, [11, 0]) == [True, False]
    assert class_guard.byte_boundary_violation_count([3, 5, 6, 0]) == 0
    assert class_guard.byte_boundary_violation_count([3]) == 1
    assert class_guard.byte_boundary_violation_count([3, 0]) == 1

    scores = torch.tensor([1.0, 10.0])
    candidates = torch.tensor([0, 10])
    masked = _apply_token_structural_guard(scores, candidates, class_guard)
    assert masked[0].item() == 1.0
    assert torch.isneginf(masked[1])
    assert _apply_token_structural_guard(scores, candidates, None) is scores


def test_config_validation() -> None:
    config_dir = str(ROOT / "safety_evaluation" / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        enabled = compose(
            config_name="jailbreak",
            overrides=["control.exact_dr_structural_guard=same_class"],
        )
        validate_config(enabled)

        invalid_mode = compose(
            config_name="jailbreak",
            overrides=["control.exact_dr_structural_guard=made_up"],
        )
        try:
            validate_config(invalid_mode)
        except ValueError as exc:
            assert "exact_dr_structural_guard" in str(exc)
        else:
            raise AssertionError("unknown structural guard mode was accepted")

        wrong_path = compose(
            config_name="config",
            overrides=["control.exact_dr_structural_guard=byte_special"],
        )
        try:
            validate_config(wrong_path)
        except ValueError as exc:
            assert "exact commit-time path" in str(exc)
        else:
            raise AssertionError("structural guard without exact re-pick was accepted")


def main() -> None:
    test_utf8_state_machine()
    test_guard_profiles_and_score_mask()
    test_config_validation()
    print("test_token_structural_guard_cpu: all OK")


if __name__ == "__main__":
    main()
