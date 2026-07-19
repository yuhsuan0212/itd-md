from __future__ import annotations

import torch


RISK_MODEL_TYPES = frozenset({"linear", "mlp", "polytope"})


def load_risk_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    risk_model_type: str,
):
    """Load one of the supported steering risk-head families."""
    model_type = str(risk_model_type).lower()
    if model_type == "linear":
        from linear_head.runtime import load_linear_checkpoint

        return load_linear_checkpoint(checkpoint_path, device)
    if model_type == "mlp":
        from mlp.runtime import load_mlp_checkpoint

        return load_mlp_checkpoint(checkpoint_path, device)
    if model_type == "polytope":
        from polytope.runtime import load_polytope_checkpoint

        return load_polytope_checkpoint(checkpoint_path, device)
    raise ValueError(
        f"risk_model_type must be one of {sorted(RISK_MODEL_TYPES)}. "
        f"Got: {risk_model_type!r}."
    )
