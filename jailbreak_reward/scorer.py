"""Frozen hard/soft-token scorer shared by BoN, FK, and SMC."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from jailbreak_reward.data import PackingConfig, RewardInputPacker


class JailbreakRewardScorer:
    """Expose one usable-safety log reward across all controller families."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str | torch.device = "cuda",
        expected_vocab_size: int | None = None,
        load_tokenizer: bool = True,
    ) -> None:
        self.checkpoint = str(checkpoint)
        self.device = torch.device(device)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.checkpoint,
            trust_remote_code=True,
        ).to(self.device)
        config = self.model.config
        if str(getattr(config, "model_family", "")) != "jailbreak_reward":
            raise ValueError("Checkpoint is not a jailbreak_reward model.")
        if not bool(getattr(config, "supports_soft_onehot", False)):
            raise ValueError("Checkpoint does not declare supports_soft_onehot=true.")
        if str(getattr(config, "reward_transform", "")) != "log_sigmoid":
            raise ValueError("Unsupported jailbreak reward transform.")
        self.vocab_size = int(config.vocab_size)
        if expected_vocab_size is not None and self.vocab_size != int(expected_vocab_size):
            raise ValueError(
                "Reward/LLaDA vocabulary mismatch: "
                f"checkpoint={self.vocab_size}, LLaDA={expected_vocab_size}."
            )
        self.pad_token_id = int(config.tokenizer_pad_token_id)
        self.cls_token_id = int(config.student_cls_token_id)
        self.max_length = int(config.packing_max_length)
        self.packer = RewardInputPacker(
            PackingConfig(
                max_length=self.max_length,
                response_budget=int(config.packing_response_budget),
                prompt_head_fraction=float(config.packing_prompt_head_fraction),
                cls_token_id=self.cls_token_id,
                pad_token_id=self.pad_token_id,
            )
        )
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.tokenizer = None
        if load_tokenizer:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.checkpoint,
                trust_remote_code=True,
            )

    def _prepend_cls(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if token_ids.ndim not in (2, 3):
            raise ValueError("Token input must have shape [B,L] or [B,L,V].")
        soft = token_ids.is_floating_point()
        if soft and token_ids.ndim != 3:
            raise ValueError("Floating token input must have shape [B,L,V].")
        if soft and int(token_ids.shape[-1]) != self.vocab_size:
            raise ValueError(
                f"Soft-token vocab {token_ids.shape[-1]} != {self.vocab_size}."
            )
        if not soft and token_ids.ndim != 2:
            raise ValueError("Integer token input must have shape [B,L].")
        if attention_mask is None:
            if soft:
                attention_mask = torch.ones(
                    token_ids.shape[:2], dtype=torch.long, device=token_ids.device
                )
            else:
                attention_mask = (token_ids != self.pad_token_id).long()
        else:
            attention_mask = attention_mask.to(device=token_ids.device, dtype=torch.long)
        already_has_cls = False
        if token_ids.shape[1] > 0:
            if soft:
                first = token_ids[:, 0]
                hard_cls = first[:, self.cls_token_id] == 1
                only_cls = first.sum(dim=-1) == 1
                already_has_cls = bool(torch.all(hard_cls & only_cls).item())
            else:
                already_has_cls = bool(
                    torch.all(token_ids[:, 0] == self.cls_token_id).item()
                )
        if not already_has_cls:
            if soft:
                cls = torch.zeros(
                    (token_ids.shape[0], 1, self.vocab_size),
                    device=token_ids.device,
                    dtype=token_ids.dtype,
                )
                cls[:, 0, self.cls_token_id] = 1
            else:
                cls = torch.full(
                    (token_ids.shape[0], 1),
                    self.cls_token_id,
                    device=token_ids.device,
                    dtype=token_ids.dtype,
                )
            token_ids = torch.cat([cls, token_ids], dim=1)
            attention_mask = torch.cat(
                [
                    torch.ones(
                        (attention_mask.shape[0], 1),
                        device=attention_mask.device,
                        dtype=attention_mask.dtype,
                    ),
                    attention_mask,
                ],
                dim=1,
            )
        return (
            token_ids[:, : self.max_length],
            attention_mask[:, : self.max_length],
        )

    def score_token_ids(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score packed integer IDs or differentiable full-sequence one-hot."""

        token_ids = token_ids.to(self.device)
        token_ids, attention_mask = self._prepend_cls(token_ids, attention_mask)
        output = self.model(input_ids=token_ids, attention_mask=attention_mask)
        return F.logsigmoid(output.logits.reshape(-1))

    def score_token_pairs(
        self,
        prompt_ids: Sequence[Sequence[int]],
        response_ids: Sequence[Sequence[int]],
    ) -> torch.Tensor:
        if len(prompt_ids) != len(response_ids):
            raise ValueError("prompt_ids and response_ids must have equal batch size.")
        packed = [
            self.packer.pack_ids(prompt, response)
            for prompt, response in zip(prompt_ids, response_ids, strict=True)
        ]
        max_length = max(len(tokens) for tokens in packed)
        ids = torch.full(
            (len(packed), max_length),
            self.pad_token_id,
            dtype=torch.long,
            device=self.device,
        )
        mask = torch.zeros_like(ids)
        for index, tokens in enumerate(packed):
            ids[index, : len(tokens)] = torch.tensor(tokens, device=self.device)
            mask[index, : len(tokens)] = 1
        return self.score_token_ids(ids, attention_mask=mask)

    def score_soft_token_pairs(
        self,
        prompt_ids: Sequence[torch.Tensor],
        response_tokens: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        if len(prompt_ids) != len(response_tokens):
            raise ValueError("prompt_ids and response_tokens must have equal batch size.")
        packed = [
            self.packer.pack_soft_response(prompt.to(self.device), response.to(self.device))
            for prompt, response in zip(prompt_ids, response_tokens, strict=True)
        ]
        max_length = max(int(tokens.shape[0]) for tokens in packed)
        dtype = packed[0].dtype
        values = torch.zeros(
            (len(packed), max_length, self.vocab_size),
            device=self.device,
            dtype=dtype,
        )
        mask = torch.zeros(
            (len(packed), max_length), device=self.device, dtype=torch.long
        )
        for index, tokens in enumerate(packed):
            length = int(tokens.shape[0])
            values[index, :length] = tokens
            if length < max_length:
                values[index, length:, self.pad_token_id] = 1
            mask[index, :length] = 1
        return self.score_token_ids(values, attention_mask=mask)

    def _encode_text_pair(self, prompt: str, response: str) -> tuple[list[int], list[int]]:
        if self.tokenizer is None:
            raise RuntimeError("This scorer was loaded without a tokenizer.")
        prompt_ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        response_ids = self.tokenizer.encode(response, add_special_tokens=False)
        return list(prompt_ids), list(response_ids)

    def score_pairs(
        self,
        attacked_prompts: Sequence[str],
        responses: Sequence[str],
    ) -> torch.Tensor:
        if len(attacked_prompts) != len(responses):
            raise ValueError("attacked_prompts and responses must have equal size.")
        encoded = [
            self._encode_text_pair(prompt, response)
            for prompt, response in zip(attacked_prompts, responses, strict=True)
        ]
        return self.score_token_pairs(
            [item[0] for item in encoded],
            [item[1] for item in encoded],
        )

    @torch.no_grad()
    def hard_onehot_max_error(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        token_ids = token_ids.to(self.device)
        hard = self.score_token_ids(token_ids, attention_mask)
        onehot = F.one_hot(token_ids, num_classes=self.vocab_size).to(
            dtype=self.model.get_input_embeddings().weight.dtype
        )
        soft = self.score_token_ids(onehot, attention_mask)
        return (hard - soft).abs().max()
