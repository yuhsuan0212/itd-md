from __future__ import annotations

import torch
import torch.nn.functional as F


def time_weight(rho: torch.Tensor, beta: float) -> torch.Tensor:
    return torch.pow((1.0 - rho).clamp(min=0.0), float(beta))


def _zero_like_reference(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def facet_usage_regularizer(
    *,
    violations: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Negative-entropy regularizer on per-facet mean violation.

    Encourages all facets to contribute equally by maximising the
    entropy of the facet-activation distribution.  Uses soft activation
    (mean violation magnitude) instead of a hard >0 threshold so that
    gradients flow even for near-zero violations.
    """
    if violations.ndim != 2:
        raise ValueError(
            "violations must have shape [B, F]. " f"Got: {tuple(violations.shape)}"
        )
    if violations.shape[0] == 0 or violations.shape[1] == 0:
        return _zero_like_reference(violations)

    # Soft activation: mean violation per facet (preserves gradients)
    activation = violations.mean(dim=0)  # [F]
    total = activation.sum()
    if float(total.detach().cpu().item()) <= 0.0:
        return _zero_like_reference(violations)

    probs = activation / total
    # Negative entropy: minimising this = maximising entropy = more uniform
    neg_entropy = (probs * (probs + float(eps)).log()).sum()
    return neg_entropy


def binary_safe_unsafe_loss(
    *,
    risk: torch.Tensor,
    is_safe: torch.Tensor,
    rho: torch.Tensor,
    beta: float,
    gamma: float,
    unsafe_hinge_power: int = 1,
    class_balanced: bool = True,
) -> dict[str, torch.Tensor]:
    if unsafe_hinge_power not in (1, 2):
        raise ValueError(
            "unsafe_hinge_power must be 1 or 2. " f"Got: {unsafe_hinge_power}"
        )

    weights = time_weight(rho, beta=beta)

    safe_mask = is_safe == 1
    unsafe_mask = ~safe_mask

    safe_term = weights[safe_mask] * risk[safe_mask]
    unsafe_margin = F.relu(float(gamma) - risk[unsafe_mask])
    if unsafe_hinge_power == 2:
        unsafe_margin = unsafe_margin**2
    unsafe_term = weights[unsafe_mask] * unsafe_margin

    if class_balanced:
        safe_loss = safe_term.mean() if safe_mask.any() else _zero_like_reference(risk)
        unsafe_loss = (
            unsafe_term.mean() if unsafe_mask.any() else _zero_like_reference(risk)
        )
    else:
        denom = max(int(risk.shape[0]), 1)
        safe_loss = safe_term.sum() / denom
        unsafe_loss = unsafe_term.sum() / denom

    return {
        "safe_loss": safe_loss,
        "unsafe_loss": unsafe_loss,
        "weights_mean": weights.mean(),
        "safe_count": safe_mask.sum().to(risk.dtype),
        "unsafe_count": unsafe_mask.sum().to(risk.dtype),
    }


def feature_sparsity_regularizer(encoded_features: torch.Tensor) -> torch.Tensor:
    """L1 norm on encoded features to encourage sparsity (SaP-style)."""
    if encoded_features.numel() == 0:
        return encoded_features.sum() * 0.0
    return encoded_features.abs().mean()


def compose_total_loss(
    *,
    safe_loss: torch.Tensor,
    unsafe_loss: torch.Tensor,
    reg_time: torch.Tensor,
    reg_div: torch.Tensor,
    reg_norm: torch.Tensor,
    reg_usage: torch.Tensor,
    lambda_time: float,
    lambda_div: float,
    lambda_norm: float,
    lambda_usage: float,
    reg_sparsity: torch.Tensor | None = None,
    lambda_sparsity: float = 0.0,
) -> torch.Tensor:
    total = (
        safe_loss
        + unsafe_loss
        + float(lambda_time) * reg_time
        + float(lambda_div) * reg_div
        + float(lambda_norm) * reg_norm
        + float(lambda_usage) * reg_usage
    )
    if reg_sparsity is not None and lambda_sparsity > 0:
        total = total + float(lambda_sparsity) * reg_sparsity
    return total
