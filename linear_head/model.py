from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeDependentLinearRisk(nn.Module):
    """Noise-conditioned scalar risk from one affine head."""

    model_family = "linear"
    kind = "time_dependent_linear"

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_time_bins: int,
        rho_embed_dim: int = 32,
        risk_activation: str = "softplus",
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0. Got: {hidden_dim}")
        if num_time_bins <= 0:
            raise ValueError(f"num_time_bins must be > 0. Got: {num_time_bins}")
        if rho_embed_dim <= 0:
            raise ValueError(f"rho_embed_dim must be > 0. Got: {rho_embed_dim}")
        risk_activation = str(risk_activation).lower()
        if risk_activation != "softplus":
            raise ValueError(
                "The deployed linear head requires risk_activation='softplus'. "
                f"Got: {risk_activation!r}."
            )
        if eps < 0:
            raise ValueError(f"eps must be >= 0. Got: {eps}")

        self.hidden_dim = int(hidden_dim)
        self.num_time_bins = int(num_time_bins)
        self.rho_embed_dim = int(rho_embed_dim)
        self.risk_activation = risk_activation
        self.eps = float(eps)
        self.rho_embedding = nn.Embedding(self.num_time_bins, self.rho_embed_dim)
        self.linear = nn.Linear(self.hidden_dim + self.rho_embed_dim, 1)

    def forward(
        self,
        features: torch.Tensor,
        rho_idx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError(
                "features must have shape [B, H]. " f"Got: {tuple(features.shape)}"
            )
        if features.shape[1] != self.hidden_dim:
            raise ValueError(
                "features hidden dimension mismatch. "
                f"Expected {self.hidden_dim}, got {features.shape[1]}."
            )
        if rho_idx is None:
            raise ValueError("rho_idx is required for TimeDependentLinearRisk.")
        if rho_idx.ndim != 1:
            raise ValueError(f"rho_idx must have shape [B]. Got: {tuple(rho_idx.shape)}")
        if features.shape[0] != rho_idx.shape[0]:
            raise ValueError(
                "features and rho_idx batch size mismatch. "
                f"Got features={features.shape[0]}, rho_idx={rho_idx.shape[0]}"
            )
        rho_emb = self.rho_embedding(rho_idx.long())
        raw = self.linear(torch.cat([features, rho_emb], dim=-1)).squeeze(-1)
        return {"risk": F.softplus(raw) + self.eps, "raw_risk": raw}

    def control_loss(
        self,
        features: torch.Tensor,
        rho_idx: torch.Tensor | None = None,
        *,
        safety_margin: float = 0.0,
    ) -> torch.Tensor:
        del safety_margin
        return self(features, rho_idx)["risk"].sum()

    def export_config(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "hidden_dim": self.hidden_dim,
            "num_time_bins": self.num_time_bins,
            "rho_embed_dim": self.rho_embed_dim,
            "risk_activation": self.risk_activation,
            "eps": self.eps,
        }
