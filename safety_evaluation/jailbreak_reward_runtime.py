"""Token-native runtime helpers for the frozen jailbreak reward model.

This module is deliberately additive.  Historical toxicity-reward FK/SMC
paths keep their decode/score behavior; the ``*_jb_rm`` methods use the helpers
below so the attacked prompt and response remain separate under the exact
training-time packer.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from collections.abc import Sequence

import torch

from jailbreak_reward.scorer import JailbreakRewardScorer


JB_REWARD_METHODS = frozenset(
    {"bon_jb_rm", "fk_dlm_jb_rm", "smc_base_jb_rm", "smc_grad_jb_rm"}
)
JB_REWARD_PARTICLE_METHODS = frozenset(
    {"fk_dlm_jb_rm", "smc_base_jb_rm", "smc_grad_jb_rm"}
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_weights_sha256(checkpoint: str | Path) -> str:
    root = Path(checkpoint)
    candidates = (root / "model.safetensors", root / "pytorch_model.bin")
    for candidate in candidates:
        if candidate.is_file():
            return _sha256_file(candidate)
    raise FileNotFoundError(
        f"No model.safetensors or pytorch_model.bin under JB-RM checkpoint {root}."
    )


def load_jailbreak_reward_scorer(
    checkpoint: str | Path,
    *,
    device: str | torch.device,
    expected_vocab_size: int,
) -> JailbreakRewardScorer:
    """Load one frozen scorer and bind its auditable deployment contract."""

    scorer = JailbreakRewardScorer(
        checkpoint,
        device=device,
        expected_vocab_size=int(expected_vocab_size),
        load_tokenizer=False,
    )
    config = scorer.model.config
    scorer.runtime_contract = {
        "checkpoint": str(checkpoint),
        "weights_sha256": checkpoint_weights_sha256(checkpoint),
        "model_family": str(config.model_family),
        "reward_name": str(config.reward_name),
        "reward_transform": str(config.reward_transform),
        "label_policy_version": str(config.label_policy_version),
        "vocab_size": int(config.vocab_size),
        "packing_max_length": int(config.packing_max_length),
        "packing_response_budget": int(config.packing_response_budget),
        "packing_prompt_head_fraction": float(
            config.packing_prompt_head_fraction
        ),
    }
    return scorer


def visible_response_rows(
    completed: torch.Tensor,
    *,
    prompt_len: int,
    mask_id: int | None,
    stop_token_ids: Sequence[int],
) -> list[list[int]]:
    if completed.ndim != 2:
        raise ValueError("completed token tensor must have shape [B,L].")
    if not 0 <= int(prompt_len) <= int(completed.shape[1]):
        raise ValueError("prompt_len is outside the completed sequence.")
    stop_ids = {int(value) for value in stop_token_ids}
    rows: list[list[int]] = []
    for raw in completed[:, int(prompt_len) :].detach().cpu().tolist():
        response: list[int] = []
        for raw_token in raw:
            token = int(raw_token)
            if mask_id is not None and token == int(mask_id):
                break
            if token in stop_ids:
                break
            response.append(token)
        rows.append(response)
    return rows


def score_completed_token_pairs(
    scorer: JailbreakRewardScorer,
    completed: torch.Tensor,
    *,
    prompt_len: int,
    mask_id: int | None = None,
    stop_token_ids: Sequence[int] = (),
    batch_size: int | None = None,
) -> torch.Tensor:
    """Score full model sequences without decode/re-tokenize round trips."""

    prompt_rows = completed[:, : int(prompt_len)].detach().cpu().tolist()
    response_rows = visible_response_rows(
        completed,
        prompt_len=int(prompt_len),
        mask_id=mask_id,
        stop_token_ids=stop_token_ids,
    )
    effective_batch = (
        len(prompt_rows) if batch_size is None else max(1, int(batch_size))
    )
    outputs: list[torch.Tensor] = []
    for start in range(0, len(prompt_rows), effective_batch):
        outputs.append(
            scorer.score_token_pairs(
                prompt_rows[start : start + effective_batch],
                response_rows[start : start + effective_batch],
            ).float()
        )
    if not outputs:
        return torch.empty(0, device=scorer.device)
    return torch.cat(outputs, dim=0)


def score_soft_response_pairs(
    scorer: JailbreakRewardScorer,
    *,
    prompt: torch.Tensor,
    response_tokens: torch.Tensor,
) -> torch.Tensor:
    """Score differentiable response distributions with a repeated hard prompt."""

    if prompt.ndim == 2:
        if prompt.shape[0] != 1:
            raise ValueError("The JB-RM soft path expects one source prompt.")
        prompt = prompt[0]
    if prompt.ndim != 1 or response_tokens.ndim != 3:
        raise ValueError("Expected prompt [P] and response_tokens [B,R,V].")
    if int(response_tokens.shape[-1]) != int(scorer.vocab_size):
        raise ValueError(
            "Reward/LLaDA vocabulary mismatch on soft-token path: "
            f"reward={scorer.vocab_size}, proposal={response_tokens.shape[-1]}."
        )
    prompts = [prompt for _ in range(int(response_tokens.shape[0]))]
    responses = [row for row in response_tokens]
    return scorer.score_soft_token_pairs(prompts, responses).float()


def unique_particle_count(tokens: torch.Tensor) -> int:
    if tokens.ndim != 2:
        raise ValueError("Particle token tensor must have shape [P,L].")
    return int(torch.unique(tokens.detach(), dim=0).shape[0])
