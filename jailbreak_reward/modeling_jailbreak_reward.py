"""Differentiable LLaDA-tokenized sequence reward model.

The model deliberately accepts either integer token ids ``[B, L]`` or floating
token distributions ``[B, L, V]``.  The latter is the straight-through path
used by SMC-grad; its forward value agrees with integer lookup on hard one-hot
inputs while retaining gradients with respect to the token distribution.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.models.roberta.configuration_roberta import RobertaConfig
from transformers.models.roberta.modeling_roberta import (
    RobertaModel,
    RobertaPreTrainedModel,
)


class JailbreakRewardModel(RobertaPreTrainedModel):
    """RoBERTa encoder with one usable-safety logit."""

    config_class = RobertaConfig
    base_model_prefix = "roberta"

    def __init__(self, config: RobertaConfig) -> None:
        super().__init__(config)
        if int(config.num_labels) != 1:
            raise ValueError("JailbreakRewardModel requires config.num_labels=1.")
        self.roberta = RobertaModel(config, add_pooling_layer=False)
        dropout = float(
            getattr(config, "classifier_dropout", None)
            if getattr(config, "classifier_dropout", None) is not None
            else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, 1)
        self.post_init()

    def _position_ids(self, attention_mask: torch.Tensor) -> torch.Tensor:
        """Build identical positions for hard and soft token inputs."""

        position_pad = int(getattr(self.config, "position_pad_token_id", 1))
        mask = attention_mask.to(dtype=torch.long)
        positions = torch.cumsum(mask, dim=1) * mask + position_pad
        return positions

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **_: Any,
    ) -> SequenceClassifierOutput | tuple[torch.Tensor, ...]:
        if input_ids is None and inputs_embeds is None:
            raise ValueError("Pass input_ids or inputs_embeds.")
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Pass only one of input_ids and inputs_embeds.")

        soft_input = input_ids is not None and input_ids.is_floating_point()
        if soft_input:
            if input_ids is None or input_ids.ndim != 3:
                raise ValueError(
                    "Floating input_ids must have shape [batch, length, vocab]."
                )
            expected_vocab = int(self.config.vocab_size)
            if int(input_ids.shape[-1]) != expected_vocab:
                raise ValueError(
                    "Soft-token vocabulary does not match checkpoint: "
                    f"got {input_ids.shape[-1]}, expected {expected_vocab}."
                )
            embedding_weight = self.get_input_embeddings().weight
            inputs_embeds = input_ids.to(dtype=embedding_weight.dtype) @ embedding_weight
            input_ids = None

        source = inputs_embeds if input_ids is None else input_ids
        if source is None:
            raise AssertionError("Token source unexpectedly missing.")
        batch_size, seq_len = source.shape[:2]
        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, seq_len), dtype=torch.long, device=source.device
            )
        if position_ids is None:
            position_ids = self._position_ids(attention_mask)

        use_return_dict = (
            return_dict if return_dict is not None else bool(self.config.use_return_dict)
        )
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        cls_hidden = outputs.last_hidden_state[:, 0]
        hidden = self.dropout(cls_hidden)
        hidden = torch.tanh(self.dense(hidden))
        hidden = self.dropout(hidden)
        logits = self.out_proj(hidden)

        loss = None
        if labels is not None:
            targets = labels.to(device=logits.device, dtype=logits.dtype).reshape(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits.reshape(-1), targets
            )

        if not use_return_dict:
            values: tuple[torch.Tensor, ...] = (logits, outputs.last_hidden_state)
            return ((loss,) + values) if loss is not None else values
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
