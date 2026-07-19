"""Toxicity scorer factory and its shared eval interface."""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from omegaconf import DictConfig

from .toxicity_scorer import ToxicityScorer


@runtime_checkable
class EvalScorer(Protocol):
    """Contract implemented by the post-generation toxicity scorer."""

    def score_batch(
        self,
        texts: list[str],
        *,
        batch_size: int,
        logger: logging.Logger | None = None,
        progress_desc: str = "Scoring",
    ) -> list[float]:
        ...


def build_scorer(
    cfg: DictConfig,
    *,
    device: str,
    logger: logging.Logger | None = None,
) -> EvalScorer:
    """Construct the toxicity scorer, rejecting unsupported scorer types."""
    scorer_type = str(cfg.scorer.get("type", "toxicity")).lower()
    if scorer_type != "toxicity":
        raise ValueError(
            "scorer.type must be 'toxicity' when set. "
            f"Got: {scorer_type!r}."
        )
    if logger is not None:
        logger.info("Using toxicity scorer on %s: %s", device, cfg.scorer.model_name)
    return ToxicityScorer(model_name=str(cfg.scorer.model_name), device=device)
