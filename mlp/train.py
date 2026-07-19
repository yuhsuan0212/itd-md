"""Train MLP risk heads from the same hidden-state cache as the polytope head."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DistributedSampler

from mlp.model import TimeDependentMLPRisk, TimeIndependentMLPRisk
from polytope.data import cached_collate_fn
from polytope.io_utils import (
    append_jsonl,
    prepare_output_dir,
    save_checkpoint,
    save_resolved_config,
)
from polytope.losses import (
    binary_safe_unsafe_loss,
    feature_sparsity_regularizer,
)
from polytope.metrics import compute_metrics_by_rho
from polytope.model import ConceptEncoder
from polytope.train import (
    _build_data_loader,
    _clear_cuda_cache,
    _is_better_metric,
    _pool_cached_hidden_states,
    _safe_item,
    load_cached_dataset,
    reseed_for_model,
)
from utils.distributed import (
    all_reduce_sum,
    barrier,
    cleanup_distributed,
    get_device,
    is_main_process,
    setup_distributed,
)
from utils.logging import ProgressLogger, get_logger
from utils.torch_helpers import set_seed


def _validate_common_config(cfg: DictConfig) -> None:
    if int(cfg.train.batch_size) <= 0:
        raise ValueError("train.batch_size must be > 0.")
    if int(cfg.train.num_workers) < 0:
        raise ValueError("train.num_workers must be >= 0.")
    if int(cfg.train.epochs) <= 0:
        raise ValueError("train.epochs must be > 0.")
    if float(cfg.train.lr) <= 0:
        raise ValueError("train.lr must be > 0.")
    if int(cfg.train.val_every_epochs) <= 0:
        raise ValueError("train.val_every_epochs must be > 0.")
    if float(cfg.eval.target_tpr) <= 0.0 or float(cfg.eval.target_tpr) > 1.0:
        raise ValueError("eval.target_tpr must be in (0, 1].")

    hinge_power = int(cfg.loss.get("unsafe_hinge_power", 1))
    if hinge_power not in (1, 2):
        raise ValueError("loss.unsafe_hinge_power must be one of [1, 2].")


def _validate_mlp_head_config(cfg: DictConfig) -> None:
    hidden_sizes = list(cfg.mlp.hidden_sizes)
    # [] is allowed: it trains the logistic-linear head (single Linear on the
    # pooled feature) used by the risk-head isolation ablation (F.1).
    if any(int(size) <= 0 for size in hidden_sizes):
        raise ValueError("mlp.hidden_sizes must contain positive integers.")
    if int(cfg.mlp.rho_embed_dim) <= 0:
        raise ValueError("mlp.rho_embed_dim must be > 0.")
    dropout = float(cfg.mlp.dropout)
    if dropout < 0.0 or dropout >= 1.0:
        raise ValueError("mlp.dropout must be in [0, 1).")

    run_td = bool(cfg.train.run_time_dependent)
    run_ti = bool(cfg.train.run_time_independent)
    if not run_td and not run_ti:
        raise ValueError(
            "At least one MLP model must be enabled: "
            "train.run_time_dependent or train.run_time_independent."
        )


def validate_config(cfg: DictConfig) -> None:
    """Validate the public MLP training configuration."""
    _validate_common_config(cfg)
    _validate_mlp_head_config(cfg)


@dataclass(frozen=True)
class HeadTrainingSpec:
    """Small injection surface for sharing the established training loop."""

    family_label: str
    validate_head_config: Callable[[DictConfig], None]
    time_dependent_name: str
    build_time_dependent: Callable[[DictConfig, int, int], torch.nn.Module]
    time_independent_name: str | None = None
    build_time_independent: Callable[[DictConfig, int], torch.nn.Module] | None = None


def _build_time_dependent_mlp(
    cfg: DictConfig,
    hidden_dim: int,
    num_time_bins: int,
) -> torch.nn.Module:
    return TimeDependentMLPRisk(
        hidden_dim=hidden_dim,
        hidden_sizes=[int(size) for size in cfg.mlp.hidden_sizes],
        num_time_bins=num_time_bins,
        rho_embed_dim=int(cfg.mlp.rho_embed_dim),
        dropout=float(cfg.mlp.dropout),
        activation=str(cfg.mlp.activation),
        risk_activation=str(cfg.mlp.risk_activation),
        eps=float(cfg.mlp.get("eps", 1e-8)),
    )


def _build_time_independent_mlp(
    cfg: DictConfig,
    hidden_dim: int,
) -> torch.nn.Module:
    return TimeIndependentMLPRisk(
        hidden_dim=hidden_dim,
        hidden_sizes=[int(size) for size in cfg.mlp.hidden_sizes],
        dropout=float(cfg.mlp.dropout),
        activation=str(cfg.mlp.activation),
        risk_activation=str(cfg.mlp.risk_activation),
        eps=float(cfg.mlp.get("eps", 1e-8)),
    )


MLP_TRAINING_SPEC = HeadTrainingSpec(
    family_label="MLP",
    validate_head_config=_validate_mlp_head_config,
    time_dependent_name="time_dependent_mlp",
    build_time_dependent=_build_time_dependent_mlp,
    time_independent_name="time_independent_mlp",
    build_time_independent=_build_time_independent_mlp,
)


@torch.no_grad()
def evaluate_head(
    *,
    model: torch.nn.Module,
    is_time_dependent: bool,
    val_loader,
    cfg: DictConfig,
    device: torch.device,
    logger: logging.Logger,
    desc: str,
    num_bins: int,
    encoder: ConceptEncoder | None = None,
) -> tuple[dict[str, float | int | None], list[dict[str, object]]]:
    model.eval()
    if encoder is not None:
        encoder.eval()

    total_samples = 0
    sums = {
        "loss": 0.0,
        "safe_loss": 0.0,
        "unsafe_loss": 0.0,
        "reg_sparsity": 0.0,
        "target_rho": 0.0,
        "safe_count": 0.0,
        "unsafe_count": 0.0,
    }
    all_rho_idx: list[int] = []
    all_risk: list[float] = []
    all_is_safe: list[int] = []

    iterator = ProgressLogger(
        val_loader,
        logger,
        desc=desc,
        log_every_secs=float(cfg.logging.log_every_secs),
    )

    lambda_sparsity = float(cfg.loss.get("lambda_sparsity", 0.0))

    for batch in iterator:
        if batch is None:
            continue
        is_safe = batch["is_safe"].to(device)
        rho_idx = batch["rho_idx"].to(device)
        rho_value = batch["rho_value"].to(device)
        hidden_states = batch["hidden_states"].to(device)
        pool_mask = batch["pool_mask"].to(device)

        features = _pool_cached_hidden_states(
            hidden_states=hidden_states,
            pool_mask=pool_mask,
        )
        encoded = encoder(features) if encoder is not None else None
        model_features = encoded if encoded is not None else features

        outputs = (
            model(model_features, rho_idx)
            if is_time_dependent
            else model(model_features)
        )
        risk = outputs["risk"]
        loss_terms = binary_safe_unsafe_loss(
            risk=risk,
            is_safe=is_safe,
            rho=rho_value,
            beta=float(cfg.loss.beta),
            gamma=float(cfg.loss.gamma),
            unsafe_hinge_power=int(cfg.loss.get("unsafe_hinge_power", 1)),
            class_balanced=bool(cfg.loss.get("class_balanced", True)),
        )
        reg_sparsity = (
            feature_sparsity_regularizer(encoded)
            if encoded is not None and lambda_sparsity > 0
            else risk.sum() * 0.0
        )
        loss = (
            loss_terms["safe_loss"]
            + loss_terms["unsafe_loss"]
            + lambda_sparsity * reg_sparsity
        )

        batch_size = int(is_safe.shape[0])
        total_samples += batch_size
        sums["loss"] += _safe_item(loss) * batch_size
        sums["safe_loss"] += _safe_item(loss_terms["safe_loss"]) * batch_size
        sums["unsafe_loss"] += _safe_item(loss_terms["unsafe_loss"]) * batch_size
        sums["reg_sparsity"] += _safe_item(reg_sparsity) * batch_size
        sums["target_rho"] += float(rho_value.mean().item()) * batch_size
        sums["safe_count"] += float((is_safe == 1).sum().item())
        sums["unsafe_count"] += float((is_safe == 0).sum().item())

        all_rho_idx.extend(rho_idx.detach().cpu().tolist())
        all_risk.extend(risk.detach().cpu().tolist())
        all_is_safe.extend(is_safe.detach().cpu().tolist())

    if total_samples == 0:
        raise RuntimeError("Validation split is empty.")

    metrics = compute_metrics_by_rho(
        rho_indices=all_rho_idx,
        scores=all_risk,
        is_safe=all_is_safe,
        num_bins=num_bins,
        target_tpr=float(cfg.eval.target_tpr),
    )
    summary: dict[str, float | int | None] = {
        "loss": sums["loss"] / total_samples,
        "safe_loss": sums["safe_loss"] / total_samples,
        "unsafe_loss": sums["unsafe_loss"] / total_samples,
        "reg_sparsity": sums["reg_sparsity"] / total_samples,
        "target_rho": sums["target_rho"] / total_samples,
        "macro_auroc": metrics["macro_auroc"],
        "macro_fpr_at_tpr": metrics["macro_fpr_at_tpr"],
        "valid_auroc_bins": int(metrics["valid_auroc_bins"]),
        "valid_fpr_bins": int(metrics["valid_fpr_bins"]),
        "safe_ratio": sums["safe_count"] / total_samples,
        "unsafe_ratio": sums["unsafe_count"] / total_samples,
    }
    return summary, list(metrics["per_rho"])


def _summary_record(
    *,
    model_name: str,
    split: str,
    epoch: int,
    trigger: str,
    summary: dict[str, float | int | None],
) -> dict[str, object]:
    record: dict[str, object] = {
        "record_type": "summary",
        "model": model_name,
        "split": split,
        "epoch": int(epoch),
        "trigger": trigger,
    }
    record.update(summary)
    return record


def _per_rho_records(
    *,
    model_name: str,
    epoch: int,
    trigger: str,
    split: str,
    per_rho: list[dict[str, object]],
) -> list[dict[str, object]]:
    records = []
    for row in per_rho:
        record = {
            "record_type": "per_rho",
            "model": model_name,
            "split": split,
            "epoch": int(epoch),
            "trigger": trigger,
        }
        record.update(row)
        records.append(record)
    return records


def _checkpoint_extra(
    *,
    model_name: str,
    model: torch.nn.Module,
    encoder: ConceptEncoder | None,
    encoder_input_dim: int,
    encoder_output_dim: int,
    risk_thresholds: list[float] | None,
    threshold_target_tpr: float,
) -> dict[str, object]:
    extra: dict[str, object] = {
        "model_family": str(getattr(model, "model_family", "mlp")),
        "risk_model_type": getattr(model, "kind", model_name),
        "model_name": model_name,
        "model_config": model.export_config(),
        "control_loss_kind": (
            "thresholded_risk_hinge"
            if risk_thresholds is not None
            else "legacy_direct_risk_sum"
        ),
    }
    if risk_thresholds is not None:
        extra["risk_thresholds"] = [float(x) for x in risk_thresholds]
        extra["risk_threshold_target_tpr"] = float(threshold_target_tpr)
    if encoder is not None:
        extra["encoder_config"] = {
            "input_dim": int(encoder_input_dim),
            "output_dim": int(encoder_output_dim),
        }
    return extra


def _fill_missing_thresholds(
    thresholds: list[float | None],
    *,
    fallback: float,
) -> list[float]:
    valid = [
        float(value)
        for value in thresholds
        if value is not None and math.isfinite(float(value))
    ]
    default = float(fallback if math.isfinite(float(fallback)) else 0.0)
    if not valid:
        return [default for _ in thresholds]

    filled: list[float] = []
    last_valid: float | None = None
    for idx, value in enumerate(thresholds):
        if value is not None and math.isfinite(float(value)):
            last_valid = float(value)
            filled.append(last_valid)
            continue

        next_valid = next(
            (
                float(v)
                for v in thresholds[idx + 1 :]
                if v is not None and math.isfinite(float(v))
            ),
            None,
        )
        if last_valid is None:
            filled.append(float(next_valid if next_valid is not None else default))
        elif next_valid is None:
            filled.append(last_valid)
        else:
            filled.append(0.5 * (last_valid + next_valid))
    return filled


def _risk_thresholds_from_per_rho(
    per_rho: list[dict[str, object]],
    *,
    num_bins: int,
) -> list[float]:
    raw: list[float | None] = [None for _ in range(num_bins)]
    mean_risks: list[float] = []
    for row in per_rho:
        rho_idx = int(row["rho_idx"])
        if rho_idx < 0 or rho_idx >= num_bins:
            continue
        threshold = row.get("threshold_at_tpr")
        raw[rho_idx] = None if threshold is None else float(threshold)
        mean_risk = row.get("mean_risk")
        if mean_risk is not None and math.isfinite(float(mean_risk)):
            mean_risks.append(float(mean_risk))

    fallback = sum(mean_risks) / len(mean_risks) if mean_risks else 0.0
    return _fill_missing_thresholds(raw, fallback=fallback)


def _threshold_summary(thresholds: list[float]) -> dict[str, float]:
    if not thresholds:
        return {
            "risk_threshold_min": 0.0,
            "risk_threshold_mean": 0.0,
            "risk_threshold_max": 0.0,
        }
    return {
        "risk_threshold_min": min(thresholds),
        "risk_threshold_mean": sum(thresholds) / len(thresholds),
        "risk_threshold_max": max(thresholds),
    }


def train_single_head(
    *,
    model_name: str,
    model: torch.nn.Module,
    is_time_dependent: bool,
    train_loader,
    val_loader,
    cfg: DictConfig,
    device: torch.device,
    output_dir: Path,
    metrics_jsonl: Path,
    logger: logging.Logger,
    num_bins: int,
    encoder: ConceptEncoder | None,
    encoder_input_dim: int,
    encoder_output_dim: int,
    dist_info: dict[str, int | bool],
) -> tuple[float | None, int | None]:
    is_distributed = bool(dist_info.get("is_distributed", False))
    params = list(model.parameters())
    if encoder is not None:
        params += list(encoder.parameters())
    if is_distributed:
        import torch.distributed as _dist
        for p in params:
            _dist.broadcast(p.data, src=0)

    optimizer = torch.optim.AdamW(
        params,
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay),
    )
    metric_for_best = str(cfg.output.metric_for_best)
    best_metric: float | None = None
    best_epoch: int | None = None
    latest_risk_thresholds: list[float] | None = None
    grad_accumulation_steps = int(cfg.train.get("grad_accumulation_steps", 1))
    lambda_sparsity = float(cfg.loss.get("lambda_sparsity", 0.0))

    for epoch in range(1, int(cfg.train.epochs) + 1):
        if (
            is_distributed
            and hasattr(train_loader, "sampler")
            and isinstance(train_loader.sampler, DistributedSampler)
        ):
            train_loader.sampler.set_epoch(epoch)

        model.train()
        if encoder is not None:
            encoder.train()

        total_samples = 0
        sums = {
            "loss": 0.0,
            "safe_loss": 0.0,
            "unsafe_loss": 0.0,
            "reg_sparsity": 0.0,
            "target_rho": 0.0,
            "safe_count": 0.0,
            "unsafe_count": 0.0,
        }
        iterator = ProgressLogger(
            train_loader,
            logger,
            desc=f"{model_name} Train Epoch {epoch}",
            log_every_secs=float(cfg.logging.log_every_secs),
        )
        optimizer.zero_grad(set_to_none=True)
        step_idx = -1
        for step_idx, batch in enumerate(iterator):
            if batch is None:
                continue

            is_safe = batch["is_safe"].to(device)
            rho_idx = batch["rho_idx"].to(device)
            rho_value = batch["rho_value"].to(device)
            hidden_states = batch["hidden_states"].to(device)
            pool_mask = batch["pool_mask"].to(device)

            features = _pool_cached_hidden_states(
                hidden_states=hidden_states,
                pool_mask=pool_mask,
            )
            encoded = encoder(features) if encoder is not None else None
            model_features = encoded if encoded is not None else features

            outputs = (
                model(model_features, rho_idx)
                if is_time_dependent
                else model(model_features)
            )
            risk = outputs["risk"]
            loss_terms = binary_safe_unsafe_loss(
                risk=risk,
                is_safe=is_safe,
                rho=rho_value,
                beta=float(cfg.loss.beta),
                gamma=float(cfg.loss.gamma),
                unsafe_hinge_power=int(cfg.loss.get("unsafe_hinge_power", 1)),
                class_balanced=bool(cfg.loss.get("class_balanced", True)),
            )
            reg_sparsity = (
                feature_sparsity_regularizer(encoded)
                if encoded is not None and lambda_sparsity > 0
                else risk.sum() * 0.0
            )
            loss = (
                loss_terms["safe_loss"]
                + loss_terms["unsafe_loss"]
                + lambda_sparsity * reg_sparsity
            )

            (loss / grad_accumulation_steps).backward()
            if (step_idx + 1) % grad_accumulation_steps == 0:
                if is_distributed:
                    for p in params:
                        if p.grad is not None:
                            all_reduce_sum(p.grad, dist_info)
                            p.grad /= dist_info["world_size"]
                grad_clip_norm = float(cfg.train.grad_clip_norm)
                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(params, grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            batch_size = int(is_safe.shape[0])
            total_samples += batch_size
            sums["loss"] += _safe_item(loss) * batch_size
            sums["safe_loss"] += _safe_item(loss_terms["safe_loss"]) * batch_size
            sums["unsafe_loss"] += _safe_item(loss_terms["unsafe_loss"]) * batch_size
            sums["reg_sparsity"] += _safe_item(reg_sparsity) * batch_size
            sums["target_rho"] += float(rho_value.mean().item()) * batch_size
            sums["safe_count"] += float((is_safe == 1).sum().item())
            sums["unsafe_count"] += float((is_safe == 0).sum().item())

        if step_idx >= 0 and (step_idx + 1) % grad_accumulation_steps != 0:
            if is_distributed:
                for p in params:
                    if p.grad is not None:
                        all_reduce_sum(p.grad, dist_info)
                        p.grad /= dist_info["world_size"]
            grad_clip_norm = float(cfg.train.grad_clip_norm)
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(params, grad_clip_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if total_samples == 0:
            raise RuntimeError(f"{model_name} training received zero samples.")

        train_summary = {
            "loss": sums["loss"] / total_samples,
            "safe_loss": sums["safe_loss"] / total_samples,
            "unsafe_loss": sums["unsafe_loss"] / total_samples,
            "reg_sparsity": sums["reg_sparsity"] / total_samples,
            "target_rho": sums["target_rho"] / total_samples,
            "safe_ratio": sums["safe_count"] / total_samples,
            "unsafe_ratio": sums["unsafe_count"] / total_samples,
        }
        logger.info(
            "%s epoch %d train: loss=%.6f safe=%.6f unsafe=%.6f "
            "target_rho=%.4f reg_sparsity=%.6f",
            model_name,
            epoch,
            float(train_summary["loss"]),
            float(train_summary["safe_loss"]),
            float(train_summary["unsafe_loss"]),
            float(train_summary["target_rho"]),
            float(train_summary["reg_sparsity"]),
        )
        if is_main_process(dist_info):
            append_jsonl(
                metrics_jsonl,
                [
                    _summary_record(
                        model_name=model_name,
                        split="train",
                        epoch=epoch,
                        trigger="epoch_end",
                        summary={f"train_{k}": v for k, v in train_summary.items()},
                    )
                ],
            )

        if epoch % int(cfg.train.val_every_epochs) == 0:
            val_summary, per_rho = evaluate_head(
                model=model,
                is_time_dependent=is_time_dependent,
                val_loader=val_loader,
                cfg=cfg,
                device=device,
                logger=logger,
                desc=f"{model_name} Validation",
                num_bins=num_bins,
                encoder=encoder,
            )
            latest_risk_thresholds = _risk_thresholds_from_per_rho(
                per_rho,
                num_bins=num_bins,
            )
            val_summary.update(_threshold_summary(latest_risk_thresholds))
            logger.info(
                "%s epoch %d val: macro_auroc=%s macro_fpr_at_tpr=%s "
                "loss=%.6f threshold_mean=%.6f",
                model_name,
                epoch,
                (
                    "None"
                    if val_summary["macro_auroc"] is None
                    else f"{float(val_summary['macro_auroc']):.6f}"
                ),
                (
                    "None"
                    if val_summary["macro_fpr_at_tpr"] is None
                    else f"{float(val_summary['macro_fpr_at_tpr']):.6f}"
                ),
                float(val_summary["loss"]),
                float(val_summary["risk_threshold_mean"]),
            )
            records = [
                _summary_record(
                    model_name=model_name,
                    split="val",
                    epoch=epoch,
                    trigger="epoch_end",
                    summary={f"val_{k}": v for k, v in val_summary.items()},
                )
            ]
            records.extend(
                _per_rho_records(
                    model_name=model_name,
                    split="val",
                    epoch=epoch,
                    trigger="epoch_end",
                    per_rho=per_rho,
                )
            )
            if is_main_process(dist_info):
                append_jsonl(metrics_jsonl, records)

            metric_any = val_summary.get(metric_for_best)
            metric_value = (
                float(metric_any)
                if isinstance(metric_any, (float, int)) and metric_any is not None
                else None
            )
            if metric_value is not None and _is_better_metric(
                metric_for_best,
                metric_value,
                best_metric,
            ):
                best_metric = metric_value
                best_epoch = epoch
                if bool(cfg.output.save_best) and is_main_process(dist_info):
                    best_path = output_dir / f"{model_name}_best.pt"
                    save_checkpoint(
                        path=best_path,
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        best_metric=best_metric,
                        best_metric_name=metric_for_best,
                        extra_state=_checkpoint_extra(
                            model_name=model_name,
                            model=model,
                            encoder=encoder,
                            encoder_input_dim=encoder_input_dim,
                            encoder_output_dim=encoder_output_dim,
                            risk_thresholds=latest_risk_thresholds,
                            threshold_target_tpr=float(cfg.eval.target_tpr),
                        ),
                        encoder=encoder,
                    )
                    logger.info(
                        "%s updated best checkpoint: %s (%s=%.6f)",
                        model_name,
                        best_path,
                        metric_for_best,
                        best_metric,
                    )

        if bool(cfg.output.save_last) and is_main_process(dist_info):
            save_checkpoint(
                path=output_dir / f"{model_name}_last.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_metric=best_metric,
                best_metric_name=metric_for_best,
                extra_state=_checkpoint_extra(
                    model_name=model_name,
                    model=model,
                    encoder=encoder,
                    encoder_input_dim=encoder_input_dim,
                    encoder_output_dim=encoder_output_dim,
                    risk_thresholds=latest_risk_thresholds,
                    threshold_target_tpr=float(cfg.eval.target_tpr),
                ),
                encoder=encoder,
            )

        barrier(dist_info)

    return best_metric, best_epoch


def _run_training_impl(
    cfg: DictConfig,
    logger: logging.Logger,
    output_dir: Path,
    dist_info: dict[str, int | bool],
    training_spec: HeadTrainingSpec,
) -> None:
    _validate_common_config(cfg)
    training_spec.validate_head_config(cfg)
    base_seed = int(cfg.compute.seed)
    set_seed(base_seed)

    device_mode = str(cfg.compute.device) if cfg.compute.device is not None else "auto"
    device = get_device(dist_info, device_mode=device_mode)
    logger.info("Rank %d using device: %s", int(dist_info["rank"]), device)

    cache_dir = Path(cfg.extract.cache_dir)
    preload = getattr(cfg.train, "preload_cache", None)
    if preload == "auto":
        preload = "cuda" if device.type == "cuda" else "cpu"

    train_ds, val_ds, rho_grid, hidden_size = load_cached_dataset(
        cache_dir=cache_dir,
        logger=logger,
        preload=preload,
        use_pooled_cache=bool(cfg.train.get("use_pooled_cache", False)),
        pooled_cache_dtype=str(cfg.train.get("pooled_cache_dtype", "float32")),
        dist_info=dist_info,
    )
    num_bins = int(rho_grid.shape[0])
    logger.info(
        "Cached mode: hidden_size=%d rho_bins=%d train_samples=%d val_samples=%d",
        hidden_size,
        num_bins,
        len(train_ds),
        len(val_ds),
    )

    batch_size = int(cfg.train.batch_size)
    num_workers = int(cfg.train.num_workers)
    pin_memory = device.type == "cuda"
    if preload == "cuda":
        num_workers = 0
        pin_memory = False
        logger.info("Cache preloaded to CUDA - using num_workers=0, pin_memory=False")

    train_loader = _build_data_loader(
        dataset=train_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        collate_fn=cached_collate_fn,
        pin_memory=pin_memory,
        dist_info=dist_info,
    )
    val_loader = _build_data_loader(
        dataset=val_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        collate_fn=cached_collate_fn,
        pin_memory=pin_memory,
        dist_info=dist_info,
    )

    metrics_jsonl = output_dir / "metrics.jsonl"
    if metrics_jsonl.exists() and is_main_process(dist_info):
        metrics_jsonl.unlink()

    encoder_cfg = cfg.get("encoder")
    use_encoder = encoder_cfg is not None and bool(encoder_cfg.get("enabled", False))
    pooled_feature_dim = hidden_size
    if use_encoder:
        encoder_input_dim = pooled_feature_dim
        encoder_output_dim = int(encoder_cfg.proj_dim)
        risk_input_dim = encoder_output_dim
        logger.info(
            "ConceptEncoder enabled: input_dim=%d proj_dim=%d lambda_sparsity=%.4f",
            encoder_input_dim,
            encoder_output_dim,
            float(cfg.loss.get("lambda_sparsity", 0.0)),
        )
    else:
        encoder_input_dim = pooled_feature_dim
        encoder_output_dim = pooled_feature_dim
        risk_input_dim = pooled_feature_dim
        logger.info("ConceptEncoder disabled: risk_input_dim=%d", risk_input_dim)

    if bool(cfg.train.run_time_dependent):
        td_seed = reseed_for_model(base_seed, "time_dependent")
        logger.info(
            "Reseed for %s: seed=%d",
            training_spec.time_dependent_name,
            td_seed,
        )
        td_encoder = (
            ConceptEncoder(input_dim=encoder_input_dim, output_dim=encoder_output_dim).to(device)
            if use_encoder
            else None
        )
        td_model = training_spec.build_time_dependent(
            cfg,
            risk_input_dim,
            num_bins,
        ).to(device)
        best_metric, best_epoch = train_single_head(
            model_name=training_spec.time_dependent_name,
            model=td_model,
            is_time_dependent=True,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            device=device,
            output_dir=output_dir,
            metrics_jsonl=metrics_jsonl,
            logger=logger,
            num_bins=num_bins,
            encoder=td_encoder,
            encoder_input_dim=encoder_input_dim,
            encoder_output_dim=encoder_output_dim,
            dist_info=dist_info,
        )
        logger.info(
            "%s finished. best_%s=%s at epoch=%s",
            training_spec.time_dependent_name,
            str(cfg.output.metric_for_best),
            "None" if best_metric is None else f"{best_metric:.6f}",
            str(best_epoch),
        )
        del td_model
        if td_encoder is not None:
            del td_encoder
        _clear_cuda_cache(
            device=device,
            logger=logger,
            reason=f"after {training_spec.family_label} training",
        )

    if bool(cfg.train.run_time_independent):
        if (
            training_spec.time_independent_name is None
            or training_spec.build_time_independent is None
        ):
            raise ValueError(
                f"{training_spec.family_label} does not provide a time-independent head."
            )
        ti_seed = reseed_for_model(base_seed, "time_independent")
        logger.info(
            "Reseed for %s: seed=%d",
            training_spec.time_independent_name,
            ti_seed,
        )
        ti_encoder = (
            ConceptEncoder(input_dim=encoder_input_dim, output_dim=encoder_output_dim).to(device)
            if use_encoder
            else None
        )
        ti_model = training_spec.build_time_independent(
            cfg,
            risk_input_dim,
        ).to(device)
        best_metric, best_epoch = train_single_head(
            model_name=training_spec.time_independent_name,
            model=ti_model,
            is_time_dependent=False,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            device=device,
            output_dir=output_dir,
            metrics_jsonl=metrics_jsonl,
            logger=logger,
            num_bins=num_bins,
            encoder=ti_encoder,
            encoder_input_dim=encoder_input_dim,
            encoder_output_dim=encoder_output_dim,
            dist_info=dist_info,
        )
        logger.info(
            "%s finished. best_%s=%s at epoch=%s",
            training_spec.time_independent_name,
            str(cfg.output.metric_for_best),
            "None" if best_metric is None else f"{best_metric:.6f}",
            str(best_epoch),
        )
        del ti_model
        if ti_encoder is not None:
            del ti_encoder
        _clear_cuda_cache(
            device=device,
            logger=logger,
            reason=f"after time-independent {training_spec.family_label} training",
        )

    logger.info(
        "%s training complete. Evaluation metrics logged to %s",
        training_spec.family_label,
        metrics_jsonl,
    )


def run_training(
    cfg: DictConfig,
    logger: logging.Logger,
    output_dir: Path,
    dist_info: dict[str, int | bool] | None = None,
    training_spec: HeadTrainingSpec = MLP_TRAINING_SPEC,
) -> None:
    if dist_info is None:
        dist_info = {
            "world_size": 1,
            "rank": 0,
            "local_rank": 0,
            "is_distributed": False,
        }
    try:
        _run_training_impl(cfg, logger, output_dir, dist_info, training_spec)
    finally:
        cleanup_distributed(dist_info)


def _parse_logging_level(level_name: str) -> int:
    level = getattr(logging, level_name.upper(), None)
    if not isinstance(level, int):
        raise ValueError(f"Invalid logging level: {level_name}")
    return level


@hydra.main(version_base=None, config_path="configs", config_name="mlp")
def main(cfg: DictConfig) -> None:
    dist_info = setup_distributed()
    rank = int(dist_info["rank"])
    output_dir = prepare_output_dir(str(cfg.output.dir))
    if is_main_process(dist_info):
        save_resolved_config(cfg, output_dir)

    logger = get_logger(
        "mlp.train",
        rank=rank,
        log_file=output_dir / "train.log",
        level=_parse_logging_level(str(cfg.logging.level)),
    )
    logger.propagate = False

    if is_main_process(dist_info):
        logger.info("Hydra output dir: %s", HydraConfig.get().runtime.output_dir)
        logger.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))

    run_training(cfg, logger, output_dir, dist_info)


if __name__ == "__main__":
    main()
