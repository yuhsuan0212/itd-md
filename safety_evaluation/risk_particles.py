"""Shared-risk helpers for additive particle-control methods.

The historical FK-DLM and SMC-DDM implementations use decoded-text reward
models.  The helpers in this module deliberately do not alter those paths.
They expose REDACT's existing frozen-mask energy to the new ``*_risk``
particle kernels using hidden states that the generation backbone has already
computed.
"""

from __future__ import annotations

from typing import Any

import torch

from generate import _polytope_risk_from_hidden


@torch.no_grad()
def particle_risk_energy(
    hidden: torch.Tensor,
    tokens: torch.Tensor,
    *,
    prompt_len: int,
    mask_id: int,
    head,
    encoder,
    safety_margin: float,
) -> torch.Tensor:
    """Return REDACT's margin-augmented energy for each particle.

    Response pooling, rho binning, thresholds, and the scalar/facet duck-typed
    head surface are delegated verbatim to REDACT's established helper.  This
    adapter supplies only the masks implied by the particle token tensor.
    """

    if hidden.ndim != 3 or tokens.ndim != 2:
        raise ValueError(
            "particle hidden/tokens must have shapes [B, L, H] and [B, L]; "
            f"got hidden={tuple(hidden.shape)} tokens={tuple(tokens.shape)}"
        )
    if hidden.shape[:2] != tokens.shape:
        raise ValueError(
            "particle hidden/tokens shape mismatch: "
            f"hidden={tuple(hidden.shape)} tokens={tuple(tokens.shape)}"
        )
    if not (0 <= int(prompt_len) < tokens.shape[1]):
        raise ValueError(
            f"prompt_len must be in [0, {tokens.shape[1]}); got {prompt_len}"
        )
    if head is None:
        raise ValueError("shared-risk particle control requires a risk head")

    response_mask = torch.zeros_like(tokens, dtype=torch.bool)
    response_mask[:, int(prompt_len) :] = True
    mask_index = tokens == int(mask_id)
    return _polytope_risk_from_hidden(
        hidden,
        response_mask,
        mask_index,
        encoder,
        head,
        float(safety_margin),
        int(getattr(head, "num_time_bins", 1)),
        int(prompt_len),
    )


def summarize_energy(energy: torch.Tensor) -> dict[str, float]:
    values = energy.detach().float()
    return {
        "min": float(values.min().item()),
        "mean": float(values.mean().item()),
        "max": float(values.max().item()),
    }


def risk_provenance(head, *, safety_margin: float) -> dict[str, Any]:
    return {
        "risk_model_type": str(getattr(head, "model_type", "polytope")),
        "risk_model_kind": str(getattr(head, "kind", "unknown")),
        "num_time_bins": int(getattr(head, "num_time_bins", 1)),
        "safety_margin": float(safety_margin),
        "energy": "redact_margin_augmented_frozen_mask_risk",
    }
