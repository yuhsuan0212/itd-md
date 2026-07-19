"""Train the deployed time-dependent linear risk head."""

from __future__ import annotations

import logging
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from linear_head.model import TimeDependentLinearRisk
from mlp.train import (
    HeadTrainingSpec,
    _parse_logging_level,
    _validate_common_config,
    run_training,
)
from polytope.io_utils import prepare_output_dir, save_resolved_config
from utils.distributed import is_main_process, setup_distributed
from utils.logging import get_logger


def _validate_linear_head_config(cfg: DictConfig) -> None:
    encoder_cfg = cfg.get("encoder")
    if encoder_cfg is not None and bool(encoder_cfg.get("enabled", False)):
        raise ValueError(
            "The deployed linear head consumes pooled backbone features directly; "
            "encoder.enabled must be false."
        )
    if int(cfg.linear_head.rho_embed_dim) <= 0:
        raise ValueError("linear_head.rho_embed_dim must be > 0.")
    if str(cfg.linear_head.risk_activation).lower() != "softplus":
        raise ValueError("linear_head.risk_activation must be 'softplus'.")
    if float(cfg.linear_head.get("eps", 1e-8)) < 0:
        raise ValueError("linear_head.eps must be >= 0.")
    if not bool(cfg.train.run_time_dependent):
        raise ValueError("The deployed linear head requires run_time_dependent=true.")
    if bool(cfg.train.run_time_independent):
        raise ValueError("The deployed linear head has no time-independent variant.")


def validate_config(cfg: DictConfig) -> None:
    _validate_common_config(cfg)
    _validate_linear_head_config(cfg)


def _build_time_dependent_linear(
    cfg: DictConfig,
    hidden_dim: int,
    num_time_bins: int,
) -> torch.nn.Module:
    return TimeDependentLinearRisk(
        hidden_dim=hidden_dim,
        num_time_bins=num_time_bins,
        rho_embed_dim=int(cfg.linear_head.rho_embed_dim),
        risk_activation=str(cfg.linear_head.risk_activation),
        eps=float(cfg.linear_head.get("eps", 1e-8)),
    )


LINEAR_TRAINING_SPEC = HeadTrainingSpec(
    family_label="linear head",
    validate_head_config=_validate_linear_head_config,
    time_dependent_name="time_dependent_linear",
    build_time_dependent=_build_time_dependent_linear,
)


def run_linear_training(
    cfg: DictConfig,
    logger: logging.Logger,
    output_dir: Path,
    dist_info: dict[str, int | bool] | None = None,
) -> None:
    run_training(
        cfg,
        logger,
        output_dir,
        dist_info,
        training_spec=LINEAR_TRAINING_SPEC,
    )


@hydra.main(version_base=None, config_path="configs", config_name="linear_head")
def main(cfg: DictConfig) -> None:
    dist_info = setup_distributed()
    rank = int(dist_info["rank"])
    output_dir = prepare_output_dir(str(cfg.output.dir))
    if is_main_process(dist_info):
        save_resolved_config(cfg, output_dir)

    logger = get_logger(
        "linear_head.train",
        rank=rank,
        log_file=output_dir / "train.log",
        level=_parse_logging_level(str(cfg.logging.level)),
    )
    logger.propagate = False

    if is_main_process(dist_info):
        logger.info("Hydra output dir: %s", HydraConfig.get().runtime.output_dir)
        logger.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))

    run_linear_training(cfg, logger, output_dir, dist_info)


if __name__ == "__main__":
    main()
