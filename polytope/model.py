from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConceptEncoder(nn.Module):
    """Linear projection + ReLU, following SaP (Chen et al., ICML 2025).

    Maps raw backbone features to a disentangled, sparse representation
    where polytope facets can learn more separable safety boundaries.
    """

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.relu(self.linear(h))


class _BasePolytope(nn.Module):
    def __init__(self, *, hidden_dim: int, num_facets: int, eps: float) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0. Got: {hidden_dim}")
        if num_facets <= 0:
            raise ValueError(f"num_facets must be > 0. Got: {num_facets}")

        self.hidden_dim = int(hidden_dim)
        self.num_facets = int(num_facets)
        self.eps = float(eps)

        self.A = nn.Parameter(torch.empty(self.num_facets, self.hidden_dim))
        nn.init.normal_(self.A, mean=0.0, std=self.hidden_dim**-0.5)

    def normalized_facets(self) -> torch.Tensor:
        norms = torch.linalg.norm(self.A, dim=1, keepdim=True).clamp_min(self.eps)
        return self.A / norms

    def facet_diversity_regularizer(self) -> torch.Tensor:
        if self.num_facets < 2:
            return self.A.new_zeros(())
        normals = self.normalized_facets()
        gram = torch.matmul(normals, normals.t())
        eye = torch.eye(self.num_facets, device=gram.device, dtype=gram.dtype)
        off_diag = gram - eye
        return (off_diag**2).sum() / (self.num_facets * (self.num_facets - 1))

    def facet_norm_regularizer(self) -> torch.Tensor:
        norms = torch.linalg.norm(self.A, dim=1)
        return ((norms - 1.0) ** 2).mean()


class TimeDependentPolytope(_BasePolytope):
    """Shared-facet, piecewise-threshold polytope."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_facets: int,
        num_time_bins: int,
        b_init: float = 0.0,
        eps: float = 1e-8,
        softplus_beta: float = 5.0,
    ) -> None:
        super().__init__(hidden_dim=hidden_dim, num_facets=num_facets, eps=eps)
        if num_time_bins <= 0:
            raise ValueError(f"num_time_bins must be > 0. Got: {num_time_bins}")

        self.num_time_bins = int(num_time_bins)
        self.softplus_beta = float(softplus_beta)
        self.b_table = nn.Parameter(
            torch.full((self.num_time_bins, self.num_facets), float(b_init))
        )

    def forward(
        self, features: torch.Tensor, rho_idx: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError(
                "features must have shape [B, H]. " f"Got: {tuple(features.shape)}"
            )
        if rho_idx.ndim != 1:
            raise ValueError(
                f"rho_idx must have shape [B]. Got: {tuple(rho_idx.shape)}"
            )
        if features.shape[0] != rho_idx.shape[0]:
            raise ValueError(
                "features and rho_idx batch size mismatch. "
                f"Got features={features.shape[0]}, rho_idx={rho_idx.shape[0]}"
            )

        normals = self.normalized_facets()
        logits = torch.matmul(features, normals.t())
        thresholds = self.b_table[rho_idx]
        violations = F.relu(logits - thresholds)
        risk = (violations**2).mean(dim=-1)

        return {
            "risk": risk,
            "violations": violations,
            "thresholds": thresholds,
        }

    def time_smoothness_regularizer(self) -> torch.Tensor:
        if self.num_time_bins < 2:
            return self.b_table.new_zeros(())
        diffs = self.b_table[1:] - self.b_table[:-1]
        return (diffs**2).mean()


class TimeIndependentPolytope(_BasePolytope):
    """Baseline polytope with rho-independent threshold."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_facets: int,
        b_init: float = 0.0,
        eps: float = 1e-8,
        softplus_beta: float = 5.0,
    ) -> None:
        super().__init__(hidden_dim=hidden_dim, num_facets=num_facets, eps=eps)
        self.softplus_beta = float(softplus_beta)
        self.b_shared = nn.Parameter(torch.full((self.num_facets,), float(b_init)))

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError(
                "features must have shape [B, H]. " f"Got: {tuple(features.shape)}"
            )

        normals = self.normalized_facets()
        logits = torch.matmul(features, normals.t())
        violations = F.relu(logits - self.b_shared.unsqueeze(0))
        risk = (violations**2).mean(dim=-1)

        return {
            "risk": risk,
            "violations": violations,
            "thresholds": self.b_shared.unsqueeze(0),
        }

    def time_smoothness_regularizer(self) -> torch.Tensor:
        return self.A.new_zeros(())
