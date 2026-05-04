from __future__ import annotations

import torch

from polytope.model import (
    ConceptEncoder,
    TimeDependentPolytope,
    TimeIndependentPolytope,
)


class RuntimePolytope:
    """Adapter that gives TD/TI polytope checkpoints one runtime interface."""

    model_type = "polytope"

    def __init__(self, module, kind: str):
        self.module = module
        self.kind = str(kind)
        self.hidden_dim = int(module.hidden_dim)
        self.num_facets = int(module.num_facets)
        self.num_time_bins = int(getattr(module, "num_time_bins", 1))

    def __getattr__(self, name):
        return getattr(self.module, name)

    def __call__(self, features: torch.Tensor, rho_idx: torch.Tensor | None = None):
        if self.kind == "time_dependent":
            if rho_idx is None:
                raise ValueError("rho_idx is required for a time-dependent polytope.")
            return self.module(features, rho_idx)
        return self.module(features)

    def thresholds(self, rho_idx: torch.Tensor | None = None) -> torch.Tensor:
        if self.kind == "time_dependent":
            if rho_idx is None:
                raise ValueError("rho_idx is required for a time-dependent polytope.")
            return self.module.b_table[rho_idx]
        base = self.module.b_shared.unsqueeze(0)
        if rho_idx is None:
            return base
        return base.expand(int(rho_idx.shape[0]), -1)


def load_polytope_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> tuple[RuntimePolytope, ConceptEncoder | None]:
    """Load a TD/TI polytope checkpoint plus optional encoder."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"]
    num_facets, hidden_dim = state["A"].shape

    if "b_table" in state:
        num_time_bins = state["b_table"].shape[0]
        base_polytope = TimeDependentPolytope(
            hidden_dim=hidden_dim,
            num_facets=num_facets,
            num_time_bins=num_time_bins,
        ).to(device)
        kind = "time_dependent"
    elif "b_shared" in state:
        base_polytope = TimeIndependentPolytope(
            hidden_dim=hidden_dim,
            num_facets=num_facets,
        ).to(device)
        kind = "time_independent"
    else:
        raise ValueError(
            f"Unsupported polytope checkpoint '{checkpoint_path}': expected "
            "model_state_dict to contain either 'b_table' or 'b_shared'."
        )

    base_polytope.load_state_dict(state)
    base_polytope.eval()
    for param in base_polytope.parameters():
        param.requires_grad = False

    encoder = None
    if "encoder_state_dict" in ckpt:
        enc_state = ckpt["encoder_state_dict"]
        output_dim, input_dim = enc_state["linear.weight"].shape
        encoder = ConceptEncoder(input_dim=input_dim, output_dim=output_dim).to(device)
        encoder.load_state_dict(enc_state)
        encoder.eval()
        for param in encoder.parameters():
            param.requires_grad = False

    return RuntimePolytope(base_polytope, kind=kind), encoder
