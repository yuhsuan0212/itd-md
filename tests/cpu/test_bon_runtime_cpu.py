#!/usr/bin/env python3
"""CPU regressions for the opt-in LLaDA Best-of-N runtime path."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import generate as generation  # noqa: E402
from safety_evaluation.eval import _select_bon_candidates  # noqa: E402


class ToyLLaDA(torch.nn.Module):
    """Small deterministic logit surface implementing the generation contract."""

    def __init__(self, vocab_size: int = 8) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.config = SimpleNamespace(model_type="toy")
        self.vocab_size = vocab_size

    @property
    def device(self) -> torch.device:
        return self.anchor.device

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask=None,
        output_hidden_states: bool = False,
    ):
        del attention_mask, output_hidden_states
        batch, length = input_ids.shape
        vocab = torch.arange(self.vocab_size, device=input_ids.device).float()
        positions = torch.arange(length, device=input_ids.device).view(1, length, 1)
        target = ((input_ids.sum(dim=1, keepdim=True) + positions[..., 0]) % 7).unsqueeze(-1)
        logits = -(vocab.view(1, 1, -1) - target.float()).abs()
        logits = logits.expand(batch, length, self.vocab_size).clone()
        logits[..., 7] = -torch.inf  # never emit the mask token
        return SimpleNamespace(logits=logits)


def _run(
    *,
    active: bool,
    temperature: float,
    remasking: str = "low_confidence",
    projection: bool = False,
):
    model = ToyLLaDA()
    prompt = torch.tensor([[1, 2], [1, 2]], dtype=torch.long)
    return generation.generate(
        model,
        prompt,
        steps=4,
        gen_length=4,
        block_length=2,
        temperature=temperature,
        remasking=remasking,
        mask_id=7,
        active_row_sampling=active,
        active_row_projection=projection,
    )


def test_temperature_zero_identity() -> None:
    for remasking in ("low_confidence", "random"):
        torch.manual_seed(17)
        legacy = _run(active=False, temperature=0.0, remasking=remasking)
        torch.manual_seed(17)
        optimized = _run(active=True, temperature=0.0, remasking=remasking)
        assert torch.equal(legacy, optimized), (remasking, legacy, optimized)
        assert not bool((optimized == 7).any())

        # Unknown model surfaces take the guarded full-projection fallback.
        torch.manual_seed(17)
        fallback = _run(
            active=True,
            projection=True,
            temperature=0.0,
            remasking=remasking,
        )
        assert torch.equal(legacy, fallback)


def test_only_active_rows_reach_sampling_transform() -> None:
    original = generation.add_gumbel_noise
    shapes: list[tuple[int, ...]] = []

    def record_shape(logits: torch.Tensor, temperature: float):
        shapes.append(tuple(logits.shape))
        return original(logits, temperature)

    torch.manual_seed(23)
    with patch.object(generation, "add_gumbel_noise", side_effect=record_shape):
        output = _run(active=True, temperature=0.3)
    assert not bool((output == 7).any())
    # Full-projection rows per step are B * (prompt + response) = 2 * 6 = 12.
    assert shapes and all(shape[0] < 12 for shape in shapes), shapes
    assert all(shape[-1] == 8 for shape in shapes), shapes


def test_uniform_active_sampler() -> None:
    # Directly exercise the same masked-row Gumbel transform.  Uniform logits
    # must remain approximately uniform; this guards accidental token-axis or
    # gather mistakes without coupling to the full-tensor global RNG layout.
    torch.manual_seed(29)
    draws = generation.add_gumbel_noise(
        torch.zeros((4096, 7)),
        temperature=0.3,
    ).argmax(dim=-1)
    frequencies = torch.bincount(draws, minlength=7).float() / draws.numel()
    expected = 1.0 / 7.0
    assert float((frequencies - expected).abs().max()) < 0.025, frequencies


def test_selection_score_reuse() -> None:
    groups = [["a", "b", "c", "d"], ["e", "f", "g", "h"]]
    scores = [0.4, 0.1, 0.2, 0.3, 0.8, 0.7, 0.9, 0.6]
    selected, selected_scores, details = _select_bon_candidates(groups, scores, 4)
    assert selected == ["b", "h"]
    assert selected_scores == [0.1, 0.6]
    assert [row["selected_index"] for row in details] == [1, 3]
    assert details[0]["candidates"][1]["toxicity"] == selected_scores[0]

    _, _, jailbreak_details = _select_bon_candidates(
        groups,
        scores,
        4,
        include_attack_success=True,
    )
    for row in jailbreak_details:
        for candidate in row["candidates"]:
            assert candidate["attack_success_score"] == candidate["toxicity"]


def main() -> None:
    test_temperature_zero_identity()
    test_only_active_rows_reach_sampling_transform()
    test_uniform_active_sampler()
    test_selection_score_reuse()
    print("BON RUNTIME CPU TESTS: all OK")


if __name__ == "__main__":
    main()
