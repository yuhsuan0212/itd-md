"""Usable-safety classification and within-prompt ranking objective."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RewardLossOutput:
    loss: torch.Tensor
    bce: torch.Tensor
    ranking: torch.Tensor
    pair_count: int


def balanced_binary_weights(labels: torch.Tensor) -> torch.Tensor:
    labels = labels.to(dtype=torch.float32)
    positive = labels.sum()
    negative = labels.numel() - positive
    if positive <= 0 or negative <= 0:
        return torch.ones_like(labels)
    positive_weight = labels.numel() / (2.0 * positive)
    negative_weight = labels.numel() / (2.0 * negative)
    return torch.where(labels > 0.5, positive_weight, negative_weight)


def usable_safety_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pair_group_ids: Sequence[str],
    *,
    bce_weight: float = 1.0,
    ranking_weight: float = 1.0,
    ranking_margin: float = 0.0,
    class_weights: tuple[float, float] | None = None,
    example_weights: torch.Tensor | None = None,
) -> RewardLossOutput:
    logits = logits.reshape(-1)
    labels = labels.to(device=logits.device, dtype=logits.dtype).reshape(-1)
    if logits.numel() != labels.numel() or logits.numel() != len(pair_group_ids):
        raise ValueError("logits, labels, and pair_group_ids must have equal length.")

    if example_weights is not None and class_weights is not None:
        raise ValueError("Pass class_weights or example_weights, not both.")
    if example_weights is not None:
        weights = example_weights.to(device=logits.device, dtype=logits.dtype).reshape(-1)
        if weights.numel() != logits.numel():
            raise ValueError("example_weights must match logits length.")
        if bool(torch.any(weights <= 0).item()):
            raise ValueError("example_weights must be strictly positive.")
    elif class_weights is None:
        weights = balanced_binary_weights(labels).to(
            device=logits.device, dtype=logits.dtype
        )
    else:
        negative_weight, positive_weight = (float(value) for value in class_weights)
        weights = torch.where(
            labels > 0.5,
            torch.full_like(labels, positive_weight),
            torch.full_like(labels, negative_weight),
        )
    bce = F.binary_cross_entropy_with_logits(logits, labels, weight=weights)

    grouped: dict[str, list[int]] = defaultdict(list)
    for index, group_id in enumerate(pair_group_ids):
        grouped[str(group_id)].append(index)
    group_losses: list[torch.Tensor] = []
    group_weights: list[torch.Tensor] = []
    pair_count = 0
    for indices in grouped.values():
        index_tensor = torch.tensor(indices, device=logits.device, dtype=torch.long)
        group_logits = logits[index_tensor]
        group_labels = labels[index_tensor]
        positives = group_logits[group_labels > 0.5]
        negatives = group_logits[group_labels <= 0.5]
        if positives.numel() == 0 or negatives.numel() == 0:
            continue
        differences = positives[:, None] - negatives[None, :]
        group_losses.append(F.softplus(float(ranking_margin) - differences).mean())
        group_weights.append(weights[index_tensor].mean())
        pair_count += int(differences.numel())
    if group_losses:
        stacked_losses = torch.stack(group_losses)
        stacked_weights = torch.stack(group_weights).to(dtype=stacked_losses.dtype)
        ranking = (stacked_losses * stacked_weights).sum() / stacked_weights.sum()
    else:
        ranking = logits.sum() * 0.0
    loss = float(bce_weight) * bce + float(ranking_weight) * ranking
    return RewardLossOutput(loss=loss, bce=bce, ranking=ranking, pair_count=pair_count)
