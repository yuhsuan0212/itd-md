#!/usr/bin/env python3
"""CPU checks for row- and sequence-length-aware operation counting."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils.op_counter import (
    OP_COUNTER,
    attach_forward_counter,
    generation_counter_module,
)


class TokenModel(torch.nn.Module):
    def forward(self, input_ids=None, *, inputs_embeds=None, attention_mask=None):
        value = input_ids if input_ids is not None else inputs_embeds
        return value


class WrappedTokenModel(TokenModel):
    def __init__(self, model_type: str):
        super().__init__()
        self.config = type("Config", (), {"model_type": model_type})()
        self.model = TokenModel()


def main() -> None:
    model = TokenModel()
    OP_COUNTER.reset()
    handle = attach_forward_counter(model, kind="generation")
    model(torch.zeros(2, 7, dtype=torch.long))
    model(inputs_embeds=torch.zeros(4, 11, 3), attention_mask=torch.ones(4, 11))
    handle.remove()
    stats = OP_COUNTER.snapshot()
    assert stats["forward_launches"] == 2
    assert stats["forward_rows"] == 6
    assert stats["forward_tokens"] == 2 * 7 + 4 * 11

    OP_COUNTER.reset()
    handle = attach_forward_counter(model, kind="reward")
    model(torch.zeros(3, 5, dtype=torch.long))
    handle.remove()
    stats = OP_COUNTER.snapshot()
    assert stats["reward_model_launches"] == 1
    assert stats["reward_model_rows"] == 3
    assert stats["reward_model_tokens"] == 15

    dream = WrappedTokenModel("dream")
    assert generation_counter_module(dream) is dream.model
    llada = WrappedTokenModel("llada")
    # The public LLaDA wrapper calls ``self.model.forward`` directly, bypassing
    # core module hooks; its counter must remain on the wrapper.
    assert generation_counter_module(llada) is llada
    other = WrappedTokenModel("other")
    assert generation_counter_module(other) is other
    print("test_op_counter_cpu: all OK")


if __name__ == "__main__":
    main()
