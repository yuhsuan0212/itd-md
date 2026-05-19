from __future__ import annotations

from dataclasses import dataclass
import logging

import torch
from omegaconf import DictConfig

from polytope.runtime import load_polytope_checkpoint
from safety_evaluation.methods import METHODS_NEEDING_RISK_MODEL
from safety_evaluation.toxicity_scorer import ToxicityScorer


def _risk_checkpoint_path(cfg: DictConfig) -> str:
    ckpt = cfg.control.get("risk_checkpoint", None)
    if ckpt is None or str(ckpt).lower() == "null":
        ckpt = cfg.control.polytope_checkpoint
    return str(ckpt)


def is_cuda_oom_error(exc: RuntimeError) -> bool:
    return "out of memory" in str(exc).lower()


@dataclass
class ControlRuntime:
    polytope: object | None = None
    encoder: torch.nn.Module | None = None
    reward_scorer: ToxicityScorer | None = None


def _load_toxicity_reward_scorer(
    *,
    model_name: str,
    requested_device: str,
    logger: logging.Logger,
    label: str,
) -> ToxicityScorer:
    runtime_device = str(requested_device).lower()
    if runtime_device == "auto":
        runtime_device = "cuda" if torch.cuda.is_available() else "cpu"
    if runtime_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"{label} is set to 'cuda' but CUDA is unavailable.")

    try:
        logger.info("Loading %s on %s: %s", label, runtime_device, model_name)
        return ToxicityScorer(model_name=model_name, device=runtime_device)
    except RuntimeError as exc:
        should_retry_on_cpu = runtime_device == "cuda" and is_cuda_oom_error(exc)
        if not should_retry_on_cpu:
            raise
        logger.warning("CUDA OOM while loading %s on GPU; retrying on CPU.", label)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return ToxicityScorer(model_name=model_name, device="cpu")


def load_control_runtime(
    *,
    cfg: DictConfig,
    device: torch.device,
    logger: logging.Logger,
    control_method: str,
    scorer_model_name: str,
) -> ControlRuntime:
    runtime = ControlRuntime()

    if control_method in METHODS_NEEDING_RISK_MODEL:
        ckpt_path = _risk_checkpoint_path(cfg)
        risk_model_type = str(cfg.control.get("risk_model_type", "polytope")).lower()
        if risk_model_type == "mlp":
            from mlp.runtime import load_mlp_checkpoint

            logger.info("Loading MLP risk checkpoint: %s", ckpt_path)
            runtime.polytope, runtime.encoder = load_mlp_checkpoint(ckpt_path, device)
        else:
            logger.info("Loading polytope checkpoint: %s", ckpt_path)
            runtime.polytope, runtime.encoder = load_polytope_checkpoint(
                ckpt_path,
                device,
            )
        logger.info(
            "Risk model loaded: type=%s, kind=%s, hidden_dim=%d, "
            "num_facets=%s, num_time_bins=%d, encoder=%s, control_loss=%s",
            risk_model_type,
            getattr(runtime.polytope, "kind", "unknown"),
            runtime.polytope.hidden_dim,
            str(getattr(runtime.polytope, "num_facets", "NA")),
            runtime.polytope.num_time_bins,
            "yes" if runtime.encoder is not None else "no",
            str(getattr(runtime.polytope, "control_loss_kind", "default")),
        )

    if control_method == "fk_dlm":
        runtime.reward_scorer = _load_toxicity_reward_scorer(
            model_name=scorer_model_name,
            requested_device=str(cfg.get("fk_steering", {}).get("reward_device", "auto")),
            logger=logger,
            label="FK-DLM reward scorer",
        )

    return runtime


def release_control_runtime(runtime: ControlRuntime) -> None:
    if runtime.encoder is not None:
        del runtime.encoder
        runtime.encoder = None
    if runtime.polytope is not None:
        del runtime.polytope
        runtime.polytope = None
    if runtime.reward_scorer is not None:
        del runtime.reward_scorer
        runtime.reward_scorer = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
