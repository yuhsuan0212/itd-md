"""Shared mask-aware mean pooling for LLaDA hidden states.

Provides the single supported feature pooling strategy:
``mask_aware_mean``.  The pool mask is built from unmasked response
tokens and recovers to all response tokens when every response token was
corrupted by noise.
"""

from __future__ import annotations

import torch


def masked_mean_pool(
    hidden_states: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mean-pool over positions where ``mask`` is True. [B,L,H]+[B,L]->[B,H]"""
    mask_f = mask.unsqueeze(-1).to(hidden_states.dtype)
    denom = mask_f.sum(dim=1).clamp_min(eps)
    return (hidden_states * mask_f).sum(dim=1) / denom


def build_pool_mask(
    unmasked_response_mask: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Build per-sample pooling mask.

    Primary: *unmasked_response_mask* (tokens NOT corrupted by noise).
    Recovery path: *response_mask* (all response tokens), used when every
    response token was corrupted.

    Returns:
        mask: [B, L] boolean tensor.
    """
    use_primary = unmasked_response_mask.sum(dim=1) > 0  # [B]
    return torch.where(
        use_primary.unsqueeze(1),
        unmasked_response_mask.bool(),
        response_mask.bool(),
    )
