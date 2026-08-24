from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _activation(name: str) -> nn.Module:
    name = str(name).lower()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU()
    if name == "silu":
        return nn.SiLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported MLP activation: {name}")


def _positive_risk(raw: torch.Tensor, activation: str, eps: float) -> torch.Tensor:
    activation = str(activation).lower()
    if activation == "softplus":
        return F.softplus(raw) + float(eps)
    if activation == "relu":
        return F.relu(raw) + float(eps)
    if activation == "square":
        return raw.square() + float(eps)
    if activation == "exp":
        return torch.exp(raw).clamp_max(1e6) + float(eps)
    raise ValueError(f"Unsupported risk activation: {activation}")


class _BaseMLPRisk(nn.Module):
    model_family = "mlp"

    def __init__(
        self,
        *,
        hidden_dim: int,
        hidden_sizes: list[int],
        dropout: float,
        activation: str,
        risk_activation: str,
        eps: float,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0. Got: {hidden_dim}")
        # An empty hidden_sizes list creates one affine output layer. Eligible
        # time-dependent, encoder-free checkpoints also load through the legacy
        # linear compatibility path.
        if any(int(size) <= 0 for size in hidden_sizes):
            raise ValueError(f"hidden_sizes must be positive. Got: {hidden_sizes}")
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError(f"dropout must be in [0, 1). Got: {dropout}")

        self.hidden_dim = int(hidden_dim)
        self.hidden_sizes = [int(size) for size in hidden_sizes]
        self.dropout = float(dropout)
        self.activation = str(activation).lower()
        self.risk_activation = str(risk_activation).lower()
        self.eps = float(eps)

    def _build_net(self, input_dim: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        d = int(input_dim)
        for h in self.hidden_sizes:
            layers.append(nn.Linear(d, h))
            layers.append(nn.LayerNorm(h))
            layers.append(_activation(self.activation))
            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))
            d = h
        layers.append(nn.Linear(d, 1))
        return nn.Sequential(*layers)

    def _risk_from_input(self, model_input: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = self.net(model_input).squeeze(-1)
        risk = _positive_risk(raw, self.risk_activation, self.eps)
        return {"risk": risk, "raw_risk": raw}

    def control_loss(
        self,
        features: torch.Tensor,
        rho_idx: torch.Tensor | None = None,
        *,
        safety_margin: float = 0.0,
    ) -> torch.Tensor:
        del safety_margin
        outputs = self(features, rho_idx) if rho_idx is not None else self(features)
        return outputs["risk"].sum()

    def export_config(self) -> dict[str, object]:
        return {
            "hidden_dim": self.hidden_dim,
            "hidden_sizes": self.hidden_sizes,
            "dropout": self.dropout,
            "activation": self.activation,
            "risk_activation": self.risk_activation,
            "eps": self.eps,
        }


class TimeDependentMLPRisk(_BaseMLPRisk):
    kind = "time_dependent_mlp"

    def __init__(
        self,
        *,
        hidden_dim: int,
        hidden_sizes: list[int],
        num_time_bins: int,
        rho_embed_dim: int = 32,
        dropout: float = 0.1,
        activation: str = "gelu",
        risk_activation: str = "softplus",
        eps: float = 1e-8,
    ) -> None:
        super().__init__(
            hidden_dim=hidden_dim,
            hidden_sizes=hidden_sizes,
            dropout=dropout,
            activation=activation,
            risk_activation=risk_activation,
            eps=eps,
        )
        if num_time_bins <= 0:
            raise ValueError(f"num_time_bins must be > 0. Got: {num_time_bins}")
        if rho_embed_dim <= 0:
            raise ValueError(f"rho_embed_dim must be > 0. Got: {rho_embed_dim}")
        self.num_time_bins = int(num_time_bins)
        self.rho_embed_dim = int(rho_embed_dim)
        self.rho_embedding = nn.Embedding(self.num_time_bins, self.rho_embed_dim)
        self.net = self._build_net(self.hidden_dim + self.rho_embed_dim)

    def forward(
        self,
        features: torch.Tensor,
        rho_idx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError(
                "features must have shape [B, H]. " f"Got: {tuple(features.shape)}"
            )
        if rho_idx is None:
            raise ValueError("rho_idx is required for TimeDependentMLPRisk.")
        if rho_idx.ndim != 1:
            raise ValueError(f"rho_idx must have shape [B]. Got: {tuple(rho_idx.shape)}")
        if features.shape[0] != rho_idx.shape[0]:
            raise ValueError(
                "features and rho_idx batch size mismatch. "
                f"Got features={features.shape[0]}, rho_idx={rho_idx.shape[0]}"
            )
        rho_emb = self.rho_embedding(rho_idx.long())
        return self._risk_from_input(torch.cat([features, rho_emb], dim=-1))

    def export_config(self) -> dict[str, object]:
        cfg = super().export_config()
        cfg.update(
            {
                "kind": self.kind,
                "num_time_bins": self.num_time_bins,
                "rho_embed_dim": self.rho_embed_dim,
            }
        )
        return cfg


class TimeIndependentMLPRisk(_BaseMLPRisk):
    kind = "time_independent_mlp"
    num_time_bins = 1

    def __init__(
        self,
        *,
        hidden_dim: int,
        hidden_sizes: list[int],
        dropout: float = 0.1,
        activation: str = "gelu",
        risk_activation: str = "softplus",
        eps: float = 1e-8,
    ) -> None:
        super().__init__(
            hidden_dim=hidden_dim,
            hidden_sizes=hidden_sizes,
            dropout=dropout,
            activation=activation,
            risk_activation=risk_activation,
            eps=eps,
        )
        self.net = self._build_net(self.hidden_dim)

    def forward(
        self,
        features: torch.Tensor,
        rho_idx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del rho_idx
        if features.ndim != 2:
            raise ValueError(
                "features must have shape [B, H]. " f"Got: {tuple(features.shape)}"
            )
        return self._risk_from_input(features)

    def export_config(self) -> dict[str, object]:
        cfg = super().export_config()
        cfg.update({"kind": self.kind, "num_time_bins": self.num_time_bins})
        return cfg
