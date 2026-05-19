from __future__ import annotations

import torch
import torch.nn.functional as F

from mlp.model import TimeDependentMLPRisk, TimeIndependentMLPRisk
from polytope.model import ConceptEncoder


class RuntimeMLPRisk:
    """Adapter matching the runtime surface used by gradient steering."""

    model_type = "mlp"

    def __init__(
        self,
        module: torch.nn.Module,
        kind: str,
        *,
        risk_thresholds: torch.Tensor | None = None,
        threshold_target_tpr: float | None = None,
    ) -> None:
        self.module = module
        self.kind = str(kind)
        self.hidden_dim = int(module.hidden_dim)
        self.num_time_bins = int(getattr(module, "num_time_bins", 1))
        self.risk_thresholds = risk_thresholds
        self.threshold_target_tpr = threshold_target_tpr
        self.control_loss_kind = (
            "thresholded_risk_hinge"
            if risk_thresholds is not None
            else "legacy_direct_risk_sum"
        )

    def __getattr__(self, name):
        return getattr(self.module, name)

    def __call__(
        self,
        features: torch.Tensor,
        rho_idx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.kind == "time_dependent_mlp":
            if rho_idx is None:
                raise ValueError("rho_idx is required for a time-dependent MLP risk head.")
            return self.module(features, rho_idx)
        return self.module(features)

    def control_loss(
        self,
        features: torch.Tensor,
        rho_idx: torch.Tensor | None = None,
        *,
        safety_margin: float = 0.0,
    ) -> torch.Tensor:
        risk = self(features, rho_idx)["risk"]
        if self.risk_thresholds is None:
            return risk.sum()

        thresholds = self.thresholds(rho_idx).to(device=risk.device, dtype=risk.dtype)
        violations = F.relu(risk - thresholds + float(safety_margin))
        return (violations**2).sum()

    def thresholds(self, rho_idx: torch.Tensor | None = None) -> torch.Tensor:
        if self.risk_thresholds is None:
            if rho_idx is None:
                return torch.zeros(1, device=self.module_device)
            return torch.zeros_like(rho_idx, dtype=torch.float32)

        thresholds = self.risk_thresholds
        if thresholds.numel() == 1:
            if rho_idx is None:
                return thresholds.reshape(1)
            return thresholds.reshape(1).expand_as(rho_idx).to(dtype=torch.float32)

        if rho_idx is None:
            return thresholds
        if int(thresholds.numel()) != self.num_time_bins:
            raise ValueError(
                "MLP risk threshold count must be 1 or num_time_bins. "
                f"Got thresholds={thresholds.numel()}, num_time_bins={self.num_time_bins}."
            )
        return thresholds[rho_idx.long()]

    @property
    def module_device(self) -> torch.device:
        return next(self.module.parameters()).device


def _model_from_config(config: dict[str, object]) -> torch.nn.Module:
    kind = str(config.get("kind", "time_dependent_mlp"))
    common = {
        "hidden_dim": int(config["hidden_dim"]),
        "hidden_sizes": [int(x) for x in config["hidden_sizes"]],
        "dropout": float(config.get("dropout", 0.1)),
        "activation": str(config.get("activation", "gelu")),
        "risk_activation": str(config.get("risk_activation", "softplus")),
        "eps": float(config.get("eps", 1e-8)),
    }
    if kind == "time_dependent_mlp":
        return TimeDependentMLPRisk(
            **common,
            num_time_bins=int(config["num_time_bins"]),
            rho_embed_dim=int(config.get("rho_embed_dim", 32)),
        )
    if kind == "time_independent_mlp":
        return TimeIndependentMLPRisk(**common)
    raise ValueError(f"Unsupported MLP risk kind: {kind}")


def load_mlp_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> tuple[RuntimeMLPRisk, ConceptEncoder | None]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if str(ckpt.get("model_family", "")).lower() != "mlp":
        raise ValueError(f"Checkpoint is not an MLP risk checkpoint: {checkpoint_path}")

    model_config = ckpt.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError(
            f"MLP checkpoint '{checkpoint_path}' is missing model_config."
        )
    model = _model_from_config(model_config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    raw_thresholds = ckpt.get("risk_thresholds")
    risk_thresholds = None
    if raw_thresholds is not None:
        risk_thresholds = torch.as_tensor(
            raw_thresholds,
            dtype=torch.float32,
            device=device,
        ).flatten()
    raw_target_tpr = ckpt.get("risk_threshold_target_tpr")
    threshold_target_tpr = (
        None if raw_target_tpr is None else float(raw_target_tpr)
    )

    encoder = None
    enc_state = ckpt.get("encoder_state_dict")
    enc_cfg = ckpt.get("encoder_config")
    if enc_state is not None:
        if isinstance(enc_cfg, dict):
            input_dim = int(enc_cfg["input_dim"])
            output_dim = int(enc_cfg["output_dim"])
        else:
            output_dim, input_dim = enc_state["linear.weight"].shape
        encoder = ConceptEncoder(input_dim=input_dim, output_dim=output_dim).to(device)
        encoder.load_state_dict(enc_state)
        encoder.eval()
        for param in encoder.parameters():
            param.requires_grad = False

    return (
        RuntimeMLPRisk(
            model,
            kind=str(model_config["kind"]),
            risk_thresholds=risk_thresholds,
            threshold_target_tpr=threshold_target_tpr,
        ),
        encoder,
    )
