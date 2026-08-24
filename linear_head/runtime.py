from __future__ import annotations

import torch
import torch.nn.functional as F

from linear_head.model import TimeDependentLinearRisk
from mlp.runtime import RuntimeMLPRisk, load_mlp_checkpoint


class RuntimeLinearRisk:
    """Runtime adapter for native linear and compatible MLP-family checkpoints."""

    model_type = "linear"
    kind = "time_dependent_linear"

    def __init__(
        self,
        module: torch.nn.Module,
        *,
        risk_thresholds: torch.Tensor | None = None,
        threshold_target_tpr: float | None = None,
        legacy_runtime: RuntimeMLPRisk | None = None,
    ) -> None:
        self.module = module
        self.hidden_dim = int(module.hidden_dim)
        self.num_time_bins = int(module.num_time_bins)
        self.risk_thresholds = risk_thresholds
        self.threshold_target_tpr = threshold_target_tpr
        self._legacy_runtime = legacy_runtime
        self.control_loss_kind = (
            legacy_runtime.control_loss_kind
            if legacy_runtime is not None
            else (
                "thresholded_risk_hinge"
                if risk_thresholds is not None
                else "legacy_direct_risk_sum"
            )
        )

    @classmethod
    def from_legacy(cls, runtime: RuntimeMLPRisk) -> "RuntimeLinearRisk":
        return cls(
            runtime.module,
            risk_thresholds=runtime.risk_thresholds,
            threshold_target_tpr=runtime.threshold_target_tpr,
            legacy_runtime=runtime,
        )

    def __getattr__(self, name):
        return getattr(self.module, name)

    def __call__(
        self,
        features: torch.Tensor,
        rho_idx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if self._legacy_runtime is not None:
            return self._legacy_runtime(features, rho_idx)
        if rho_idx is None:
            raise ValueError("rho_idx is required for a time-dependent linear head.")
        return self.module(features, rho_idx)

    def control_loss(
        self,
        features: torch.Tensor,
        rho_idx: torch.Tensor | None = None,
        *,
        safety_margin: float = 0.0,
    ) -> torch.Tensor:
        if self._legacy_runtime is not None:
            return self._legacy_runtime.control_loss(
                features,
                rho_idx,
                safety_margin=safety_margin,
            )
        risk = self(features, rho_idx)["risk"]
        if self.risk_thresholds is None:
            return risk.sum()
        thresholds = self.thresholds(rho_idx).to(device=risk.device, dtype=risk.dtype)
        violations = F.relu(risk - thresholds + float(safety_margin))
        return (violations**2).sum()

    def thresholds(self, rho_idx: torch.Tensor | None = None) -> torch.Tensor:
        if self._legacy_runtime is not None:
            return self._legacy_runtime.thresholds(rho_idx)
        if self.risk_thresholds is None:
            if rho_idx is None:
                return torch.zeros(1, device=self.module_device)
            return torch.zeros_like(rho_idx, dtype=torch.float32)
        if self.risk_thresholds.numel() == 1:
            if rho_idx is None:
                return self.risk_thresholds.reshape(1)
            return self.risk_thresholds.reshape(1).expand_as(rho_idx).to(
                dtype=torch.float32
            )
        if rho_idx is None:
            return self.risk_thresholds
        if int(self.risk_thresholds.numel()) != self.num_time_bins:
            raise ValueError(
                "Linear risk threshold count must be 1 or num_time_bins. "
                f"Got thresholds={self.risk_thresholds.numel()}, "
                f"num_time_bins={self.num_time_bins}."
            )
        return self.risk_thresholds[rho_idx.long()]

    @property
    def module_device(self) -> torch.device:
        return next(self.module.parameters()).device


def _reject_encoder(ckpt: dict[str, object], checkpoint_path: str) -> None:
    if ckpt.get("encoder_state_dict") is not None or ckpt.get("encoder_config") is not None:
        raise ValueError(
            "Linear checkpoints must consume pooled backbone features directly "
            f"and cannot contain a ConceptEncoder: {checkpoint_path}"
        )


def _validate_legacy_linear_checkpoint(
    ckpt: dict[str, object],
    checkpoint_path: str,
) -> None:
    model_config = ckpt.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError(f"Legacy checkpoint '{checkpoint_path}' is missing model_config.")
    if str(model_config.get("kind", "")).lower() != "time_dependent_mlp":
        raise ValueError(
            "Only time-dependent hidden_sizes=[] MLP checkpoints are legacy "
            f"linear heads: {checkpoint_path}"
        )
    if list(model_config.get("hidden_sizes", [])) != []:
        raise ValueError(
            "Checkpoint is a genuine multi-layer MLP, not a linear head: "
            f"{checkpoint_path}"
        )
    _reject_encoder(ckpt, checkpoint_path)


def _load_new_linear_checkpoint(
    ckpt: dict[str, object],
    checkpoint_path: str,
    device: torch.device,
) -> tuple[RuntimeLinearRisk, None]:
    _reject_encoder(ckpt, checkpoint_path)
    model_config = ckpt.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError(f"Linear checkpoint '{checkpoint_path}' is missing model_config.")
    if str(model_config.get("kind", "")).lower() != "time_dependent_linear":
        raise ValueError(
            f"Unsupported linear risk kind in checkpoint: {model_config.get('kind')!r}"
        )
    forbidden = {"hidden_sizes", "dropout", "activation"}.intersection(model_config)
    if forbidden:
        raise ValueError(
            "Linear checkpoint model_config contains MLP-only fields: "
            f"{sorted(forbidden)}"
        )
    model = TimeDependentLinearRisk(
        hidden_dim=int(model_config["hidden_dim"]),
        num_time_bins=int(model_config["num_time_bins"]),
        rho_embed_dim=int(model_config.get("rho_embed_dim", 32)),
        risk_activation=str(model_config.get("risk_activation", "softplus")),
        eps=float(model_config.get("eps", 1e-8)),
    ).to(device)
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
    return (
        RuntimeLinearRisk(
            model,
            risk_thresholds=risk_thresholds,
            threshold_target_tpr=threshold_target_tpr,
        ),
        None,
    )


def load_linear_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> tuple[RuntimeLinearRisk, None]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    family = str(ckpt.get("model_family", "")).lower()
    if family == "linear":
        return _load_new_linear_checkpoint(ckpt, checkpoint_path, device)
    if family == "mlp":
        _validate_legacy_linear_checkpoint(ckpt, checkpoint_path)
        # Keep compatible MLP-family checkpoints on their original loader and
        # runtime path; translating state keys would break exact compatibility.
        legacy_runtime, encoder = load_mlp_checkpoint(checkpoint_path, device)
        if encoder is not None:
            raise ValueError(
                f"Legacy linear checkpoint unexpectedly loaded an encoder: {checkpoint_path}"
            )
        return RuntimeLinearRisk.from_legacy(legacy_runtime), None
    raise ValueError(f"Checkpoint is not a linear risk checkpoint: {checkpoint_path}")
