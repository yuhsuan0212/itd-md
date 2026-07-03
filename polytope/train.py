"""Standalone polytope training with mask-aware mean pooling.

Trains time-dependent and time-independent polytope heads from a shared
hidden-state cache produced by :mod:`polytope.extract`.  Feature pooling
is fixed to ``mask_aware_mean``.

Usage::

    python -m polytope.extract
    python -m polytope.train
"""

from __future__ import annotations

import gc
import logging
import math
import os
import random
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, DistributedSampler

from polytope.data import (
    CachedHiddenStatesDataset,
    CachedPooledFeaturesDataset,
    cached_collate_fn,
)
from polytope.io_utils import (
    append_jsonl,
    prepare_output_dir,
    save_checkpoint,
    save_resolved_config,
)
from polytope.losses import (
    binary_safe_unsafe_loss,
    compose_total_loss,
    facet_usage_regularizer,
    feature_sparsity_regularizer,
)
from polytope.metrics import compute_metrics_by_rho
from polytope.model import (
    ConceptEncoder,
    TimeDependentPolytope,
    TimeIndependentPolytope,
)
from polytope.plots import build_evaluation_plots
from utils.distributed import (
    all_reduce_sum,
    barrier,
    cleanup_distributed,
    get_device,
    is_main_process,
    setup_distributed,
)
from utils.logging import ProgressLogger, get_logger
from utils.pooling import masked_mean_pool
from utils.torch_helpers import set_seed

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

def validate_config(cfg: DictConfig) -> None:
    if int(cfg.model.max_length) <= 0:
        raise ValueError("model.max_length must be > 0.")
    if int(cfg.noise.rhos_number) <= 0:
        raise ValueError("noise.rhos_number must be > 0.")

    if int(cfg.polytope.num_facets) <= 0:
        raise ValueError("polytope.num_facets must be > 0.")
    if int(cfg.train.batch_size) <= 0:
        raise ValueError("train.batch_size must be > 0.")
    if int(cfg.train.num_workers) < 0:
        raise ValueError("train.num_workers must be >= 0.")
    if int(cfg.train.epochs) <= 0:
        raise ValueError("train.epochs must be > 0.")
    if float(cfg.train.lr) <= 0:
        raise ValueError("train.lr must be > 0.")

    train_split = float(cfg.train.train_split)
    if train_split <= 0.0 or train_split >= 1.0:
        raise ValueError("train.train_split must be in (0, 1).")

    val_every = int(cfg.train.val_every_epochs)
    if val_every <= 0:
        raise ValueError("train.val_every_epochs must be > 0.")

    if float(cfg.eval.target_tpr) <= 0.0 or float(cfg.eval.target_tpr) > 1.0:
        raise ValueError("eval.target_tpr must be in (0, 1].")

    hinge_power = int(cfg.loss.get("unsafe_hinge_power", 1))
    if hinge_power not in (1, 2):
        raise ValueError(
            "loss.unsafe_hinge_power must be one of [1, 2]. " f"Got: {hinge_power}"
        )
    if float(cfg.loss.get("usage_eps", 1e-6)) <= 0:
        raise ValueError("loss.usage_eps must be > 0.")

    run_td = bool(cfg.train.run_time_dependent)
    run_ti = bool(cfg.train.run_time_independent)
    if not run_td and not run_ti:
        raise ValueError(
            "At least one model must be enabled: "
            "train.run_time_dependent or train.run_time_independent."
        )

    freeze_epochs = int(cfg.train.get("freeze_threshold_epochs", 0))
    if freeze_epochs < 0:
        raise ValueError("train.freeze_threshold_epochs must be >= 0.")

    dead_cfg = cfg.train.get("dead_facet")
    if dead_cfg is not None:
        if float(dead_cfg.get("min_activation", 1e-4)) < 0:
            raise ValueError("train.dead_facet.min_activation must be >= 0.")
        if int(dead_cfg.get("patience_epochs", 2)) <= 0:
            raise ValueError("train.dead_facet.patience_epochs must be > 0.")
        max_reinit_frac = float(dead_cfg.get("max_reinit_frac", 0.25))
        if max_reinit_frac < 0.0 or max_reinit_frac > 1.0:
            raise ValueError("train.dead_facet.max_reinit_frac must be in [0, 1].")
        if float(dead_cfg.get("reinit_std_scale", 1.0)) <= 0:
            raise ValueError("train.dead_facet.reinit_std_scale must be > 0.")


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------

def reseed_for_model(base_seed: int, model_name: str) -> int:
    """Deterministic per-model reseed so TI/TD runs are isolated."""
    offsets = {
        "time_dependent": 0,
        "time_independent": 1,
    }
    offset = offsets.get(model_name, 0)
    model_seed = int(base_seed) + int(offset)
    set_seed(model_seed)
    return model_seed


def _safe_item(value: torch.Tensor) -> float:
    return float(value.detach().cpu().item())


def _facet_usage_stats(
    activation: torch.Tensor,
    *,
    active_threshold: float,
) -> dict[str, float | int]:
    activation = activation.clamp_min(0.0)
    total = activation.sum()
    if float(total.detach().cpu().item()) <= 0.0:
        n = int(activation.numel())
        return {
            "dominant_share": 0.0,
            "active_facets_count": 0,
            "hhi": 0.0,
            "effective_facets": 0.0,
            "mean_activation": 0.0,
            "max_activation": 0.0,
            "min_activation": 0.0,
            "num_facets": n,
        }

    probs = activation / total
    hhi = float((probs**2).sum().item())
    effective = float((1.0 / hhi) if hhi > 0 else 0.0)
    return {
        "dominant_share": float(probs.max().item()),
        "active_facets_count": int((activation > float(active_threshold)).sum().item()),
        "hhi": hhi,
        "effective_facets": effective,
        "mean_activation": float(activation.mean().item()),
        "max_activation": float(activation.max().item()),
        "min_activation": float(activation.min().item()),
        "num_facets": int(activation.numel()),
    }


def _zero_optimizer_state_for_facets(
    *,
    optimizer: torch.optim.Optimizer,
    param: torch.nn.Parameter,
    facet_indices: torch.Tensor,
    axis: int,
) -> None:
    if facet_indices.numel() == 0:
        return
    state = optimizer.state.get(param)
    if not state:
        return

    for value in state.values():
        if not torch.is_tensor(value):
            continue
        if value.shape != param.shape:
            continue
        idx = facet_indices.to(device=value.device, dtype=torch.long)
        if axis == 0:
            value[idx] = 0
        elif axis == 1:
            value[:, idx] = 0
        else:
            raise ValueError(f"Unsupported axis for optimizer state reset: {axis}")


def _reinit_dead_facets(
    *,
    model: torch.nn.Module,
    is_time_dependent: bool,
    cfg: DictConfig,
    dead_streak: torch.Tensor,
    facet_activation: torch.Tensor,
    optimizer: torch.optim.Optimizer,
) -> tuple[int, list[int]]:
    dead_cfg = cfg.train.get("dead_facet")
    if dead_cfg is None or not bool(dead_cfg.get("enabled", False)):
        return 0, []

    min_activation = float(dead_cfg.get("min_activation", 1e-4))
    patience_epochs = int(dead_cfg.get("patience_epochs", 2))
    max_reinit_frac = float(dead_cfg.get("max_reinit_frac", 0.25))
    reset_optimizer_state = bool(dead_cfg.get("reset_optimizer_state", True))
    reinit_std_scale = float(dead_cfg.get("reinit_std_scale", 1.0))

    dead_mask = facet_activation < min_activation
    dead_streak[dead_mask] += 1
    dead_streak[~dead_mask] = 0

    candidates = torch.nonzero(dead_streak >= patience_epochs, as_tuple=False).flatten()
    if candidates.numel() == 0 or max_reinit_frac <= 0.0:
        return 0, []

    max_reinit = int(math.floor(max_reinit_frac * facet_activation.numel()))
    if max_reinit <= 0:
        return 0, []
    if candidates.numel() > max_reinit:
        cand_act = facet_activation[candidates]
        keep = torch.argsort(cand_act, descending=False)[:max_reinit]
        candidates = candidates[keep]

    std = (int(model.hidden_dim) ** -0.5) * reinit_std_scale

    with torch.no_grad():
        model.A.data[candidates].normal_(mean=0.0, std=std)
        if is_time_dependent and isinstance(model, TimeDependentPolytope):
            reinit_b = 0.0
            model.b_table.data[:, candidates] = reinit_b
            if reset_optimizer_state:
                _zero_optimizer_state_for_facets(
                    optimizer=optimizer,
                    param=model.b_table,
                    facet_indices=candidates,
                    axis=1,
                )
        elif isinstance(model, TimeIndependentPolytope):
            ti_b_init = float(
                cfg.polytope.get("time_independent_b_init", cfg.polytope.b_init)
            )
            model.b_shared.data[candidates] = ti_b_init
            if reset_optimizer_state:
                _zero_optimizer_state_for_facets(
                    optimizer=optimizer,
                    param=model.b_shared,
                    facet_indices=candidates,
                    axis=0,
                )

        if reset_optimizer_state:
            _zero_optimizer_state_for_facets(
                optimizer=optimizer,
                param=model.A,
                facet_indices=candidates,
                axis=0,
            )

    dead_streak[candidates] = 0
    return int(candidates.numel()), candidates.detach().cpu().tolist()


def _is_higher_better(metric_name: str) -> bool:
    metric_name = metric_name.lower()
    return not any(token in metric_name for token in ("loss", "fpr", "error"))


def _is_better_metric(
    metric_name: str, new_value: float, best_value: float | None
) -> bool:
    if best_value is None:
        return True
    if _is_higher_better(metric_name):
        return new_value > best_value
    return new_value < best_value


def _clear_cuda_cache(
    *,
    device: torch.device,
    logger: logging.Logger,
    reason: str,
) -> None:
    """Release unreferenced Python/CUDA memory before the next training phase."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        logger.info("Cleared Python/CUDA cache (%s).", reason)
    else:
        logger.info("Cleared Python cache (%s).", reason)


def _build_data_loader(
    *,
    dataset: Any,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    collate_fn: Any = None,
    pin_memory: bool,
    dist_info: dict[str, int | bool] | None = None,
) -> DataLoader:
    sampler = None
    if dist_info is not None and bool(dist_info.get("is_distributed", False)):
        sampler = DistributedSampler(
            dataset,
            num_replicas=int(dist_info["world_size"]),
            rank=int(dist_info["rank"]),
            shuffle=shuffle,
        )
        shuffle = False  # sampler handles shuffling
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        collate_fn=collate_fn,
    )


# ---------------------------------------------------------------------------
# Cache loading
# ---------------------------------------------------------------------------

_POOLED_CACHE_VERSION = 1


def _resolve_pooled_cache_dtype(dtype_name: str) -> tuple[str, np.dtype]:
    normalized = str(dtype_name).lower()
    aliases = {
        "fp32": "float32",
        "float": "float32",
        "float32": "float32",
        "fp16": "float16",
        "half": "float16",
        "float16": "float16",
    }
    canonical = aliases.get(normalized)
    if canonical is None:
        raise ValueError(
            "train.pooled_cache_dtype must be one of "
            "[float32, fp32, float16, fp16]. "
            f"Got: {dtype_name}"
        )
    return canonical, np.dtype(canonical)


def _pooled_cache_paths(cache_dir: Path, dtype_name: str) -> tuple[Path, Path]:
    return (
        cache_dir / f"pooled_features_{dtype_name}.bin",
        cache_dir / f"pooled_features_{dtype_name}.manifest.pt",
    )


def _pooled_cache_is_valid(
    *,
    data_path: Path,
    manifest_path: Path,
    dtype_name: str,
    hidden_size: int,
    total_tokens: int,
    num_samples: int,
) -> bool:
    if not data_path.exists() or not manifest_path.exists():
        return False
    try:
        manifest = torch.load(
            str(manifest_path),
            map_location="cpu",
            weights_only=False,
        )
    except Exception:
        return False
    expected_size = num_samples * hidden_size * np.dtype(dtype_name).itemsize
    return (
        int(manifest.get("version", -1)) == _POOLED_CACHE_VERSION
        and str(manifest.get("dtype", "")) == dtype_name
        and int(manifest.get("hidden_size", -1)) == hidden_size
        and int(manifest.get("total_tokens", -1)) == total_tokens
        and int(manifest.get("num_samples", -1)) == num_samples
        and data_path.stat().st_size == expected_size
    )


def _build_pooled_feature_cache(
    *,
    cache_dir: Path,
    hs_mmap: np.memmap,
    pm_mmap: np.memmap,
    offsets: torch.Tensor,
    hidden_size: int,
    total_tokens: int,
    num_samples: int,
    dtype_name: str,
    np_dtype: np.dtype,
    logger: logging.Logger,
) -> np.memmap:
    data_path, manifest_path = _pooled_cache_paths(cache_dir, dtype_name)
    tmp_path = data_path.with_suffix(data_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    logger.info(
        "Building pooled feature cache at %s: %d samples, H=%d, dtype=%s",
        data_path,
        num_samples,
        hidden_size,
        dtype_name,
    )
    features = np.memmap(
        str(tmp_path),
        dtype=np_dtype,
        mode="w+",
        shape=(num_samples, hidden_size),
    )
    zero = np.zeros((hidden_size,), dtype=np.float32)
    log_every = max(1, min(10000, num_samples // 20 or 1))
    for sample_idx in range(num_samples):
        start = int(offsets[sample_idx].item())
        end = int(offsets[sample_idx + 1].item())
        if end <= start:
            pooled = zero
        else:
            mask = np.asarray(pm_mmap[start:end], dtype=bool)
            if mask.any():
                pooled = np.asarray(
                    hs_mmap[start:end][mask],
                    dtype=np.float32,
                ).mean(axis=0, dtype=np.float32)
            else:
                pooled = zero
        features[sample_idx] = pooled.astype(np_dtype, copy=False)
        if (
            sample_idx == 0
            or (sample_idx + 1) % log_every == 0
            or (sample_idx + 1) == num_samples
        ):
            logger.info(
                "[pooled cache] %d/%d (%.1f%%)",
                sample_idx + 1,
                num_samples,
                100.0 * float(sample_idx + 1) / float(num_samples),
            )

    features.flush()
    del features
    tmp_path.replace(data_path)
    torch.save(
        {
            "version": _POOLED_CACHE_VERSION,
            "dtype": dtype_name,
            "hidden_size": hidden_size,
            "total_tokens": total_tokens,
            "num_samples": num_samples,
        },
        str(manifest_path),
    )
    logger.info("Pooled feature cache ready: %s", data_path)
    return np.memmap(
        str(data_path),
        dtype=np_dtype,
        mode="r",
        shape=(num_samples, hidden_size),
    )


def _open_or_build_pooled_feature_cache(
    *,
    cache_dir: Path,
    hs_mmap: np.memmap,
    pm_mmap: np.memmap,
    offsets: torch.Tensor,
    hidden_size: int,
    total_tokens: int,
    num_samples: int,
    dtype_name: str,
    np_dtype: np.dtype,
    logger: logging.Logger,
    dist_info: dict[str, int | bool] | None,
) -> np.memmap:
    data_path, manifest_path = _pooled_cache_paths(cache_dir, dtype_name)
    is_distributed = dist_info is not None and bool(
        dist_info.get("is_distributed", False)
    )

    valid = _pooled_cache_is_valid(
        data_path=data_path,
        manifest_path=manifest_path,
        dtype_name=dtype_name,
        hidden_size=hidden_size,
        total_tokens=total_tokens,
        num_samples=num_samples,
    )
    if not valid:
        if is_distributed:
            if is_main_process(dist_info):
                _build_pooled_feature_cache(
                    cache_dir=cache_dir,
                    hs_mmap=hs_mmap,
                    pm_mmap=pm_mmap,
                    offsets=offsets,
                    hidden_size=hidden_size,
                    total_tokens=total_tokens,
                    num_samples=num_samples,
                    dtype_name=dtype_name,
                    np_dtype=np_dtype,
                    logger=logger,
                )
            barrier(dist_info)
        else:
            _build_pooled_feature_cache(
                cache_dir=cache_dir,
                hs_mmap=hs_mmap,
                pm_mmap=pm_mmap,
                offsets=offsets,
                hidden_size=hidden_size,
                total_tokens=total_tokens,
                num_samples=num_samples,
                dtype_name=dtype_name,
                np_dtype=np_dtype,
                logger=logger,
            )

    if not _pooled_cache_is_valid(
        data_path=data_path,
        manifest_path=manifest_path,
        dtype_name=dtype_name,
        hidden_size=hidden_size,
        total_tokens=total_tokens,
        num_samples=num_samples,
    ):
        raise RuntimeError(f"Pooled feature cache is missing or invalid: {data_path}")

    logger.info("Using pooled feature cache: %s", data_path)
    return np.memmap(
        str(data_path),
        dtype=np_dtype,
        mode="r",
        shape=(num_samples, hidden_size),
    )


def load_cached_dataset(
    *,
    cache_dir: Path,
    logger: logging.Logger,
    preload: str | None = None,
    use_pooled_cache: bool = False,
    pooled_cache_dtype: str = "float32",
    dist_info: dict[str, int | bool] | None = None,
) -> tuple[
    CachedHiddenStatesDataset,
    CachedHiddenStatesDataset,
    torch.Tensor,
    int,
]:
    """Load pre-extracted hidden states from cache.

    Returns:
        train_ds, val_ds, rho_grid, hidden_size
    """
    manifest_path = cache_dir / "manifest.pt"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Cache manifest not found at {manifest_path}. "
            "Run `python -m polytope.extract` first."
        )

    manifest = torch.load(str(manifest_path), map_location="cpu", weights_only=False)
    offsets = manifest.get("offsets")
    is_safe = manifest["is_safe"]
    rho_idx = manifest["rho_idx"]
    rho_value = manifest["rho_value"]
    is_train = manifest["is_train"]
    dropped = manifest["dropped"]
    rho_grid = manifest["rho_grid"]
    hidden_size = int(manifest["hidden_size"])
    total_tokens = int(manifest.get("total_tokens", 0))
    num_samples = int(manifest["num_samples"])

    logger.info(
        "Loading cache from %s: %d samples, %d tokens, H=%d (raw %.1f GB)",
        cache_dir, num_samples, total_tokens, hidden_size,
        total_tokens * hidden_size * 2 / 1e9,
    )

    valid_mask = ~dropped
    train_indices = [i for i in range(num_samples) if valid_mask[i] and is_train[i]]
    val_indices = [i for i in range(num_samples) if valid_mask[i] and not is_train[i]]

    logger.info(
        "Cache split: train=%d val=%d (dropped=%d)",
        len(train_indices), len(val_indices), int(dropped.sum().item()),
    )

    if use_pooled_cache:
        dtype_name, np_dtype = _resolve_pooled_cache_dtype(pooled_cache_dtype)
        data_path, pooled_manifest_path = _pooled_cache_paths(cache_dir, dtype_name)
        if _pooled_cache_is_valid(
            data_path=data_path,
            manifest_path=pooled_manifest_path,
            dtype_name=dtype_name,
            hidden_size=hidden_size,
            total_tokens=total_tokens,
            num_samples=num_samples,
        ):
            logger.info("Using pooled feature cache: %s", data_path)
            features_mmap = np.memmap(
                str(data_path),
                dtype=np_dtype,
                mode="r",
                shape=(num_samples, hidden_size),
            )
        else:
            if offsets is None:
                raise RuntimeError(
                    "Pooled feature cache is missing and this manifest has no "
                    "token offsets to build it from. Re-run extraction."
                )
            hs_path = cache_dir / "hidden_states.bin"
            pm_path = cache_dir / "pool_masks.bin"
            if not hs_path.exists() or not pm_path.exists():
                raise RuntimeError(
                    "Pooled feature cache is missing and raw token cache files "
                    f"are unavailable: {hs_path}, {pm_path}"
                )
            hs_mmap = np.memmap(
                str(hs_path),
                dtype=np.float16, mode="r",
                shape=(total_tokens, hidden_size),
            )
            pm_mmap = np.memmap(
                str(pm_path),
                dtype=np.uint8, mode="r",
                shape=(total_tokens,),
            )
            features_mmap = _open_or_build_pooled_feature_cache(
                cache_dir=cache_dir,
                hs_mmap=hs_mmap,
                pm_mmap=pm_mmap,
                offsets=offsets,
                hidden_size=hidden_size,
                total_tokens=total_tokens,
                num_samples=num_samples,
                dtype_name=dtype_name,
                np_dtype=np_dtype,
                logger=logger,
                dist_info=dist_info,
            )
        if preload is not None:
            logger.info("Preloading pooled feature cache to %s …", preload)
            device = torch.device(preload)
            features = torch.from_numpy(np.array(features_mmap)).to(
                device=device,
                dtype=torch.float32,
            )
            del features_mmap
            logger.info(
                "Preloaded pooled features: features=%s (%.1f GB on %s)",
                list(features.shape),
                features.element_size() * features.nelement() / 1e9,
                device,
            )
        else:
            features = features_mmap

        train_ds = CachedPooledFeaturesDataset(
            features=features,
            is_safe=is_safe,
            rho_idx=rho_idx,
            rho_value=rho_value,
            indices=train_indices,
            preload=preload,
        )
        val_ds = CachedPooledFeaturesDataset(
            features=features,
            is_safe=is_safe,
            rho_idx=rho_idx,
            rho_value=rho_value,
            indices=val_indices,
            preload=preload,
        )
        return train_ds, val_ds, rho_grid, hidden_size

    if offsets is None:
        raise RuntimeError(
            "Token-cache training requires manifest offsets. This cache appears "
            "to contain pooled features only; set train.use_pooled_cache=true."
        )
    hs_mmap = np.memmap(
        str(cache_dir / "hidden_states.bin"),
        dtype=np.float16, mode="r",
        shape=(total_tokens, hidden_size),
    )
    pm_mmap = np.memmap(
        str(cache_dir / "pool_masks.bin"),
        dtype=np.uint8, mode="r",
        shape=(total_tokens,),
    )

    if preload is not None:
        logger.info("Preloading cache to %s …", preload)
        device = torch.device(preload)
        hs_preloaded = torch.from_numpy(np.array(hs_mmap)).to(
            device=device, dtype=torch.float16,
        )
        pm_preloaded = torch.from_numpy(np.array(pm_mmap)).to(
            device=device, dtype=torch.bool,
        )
        del hs_mmap, pm_mmap
        logger.info(
            "Preloaded: hs=%s pm=%s (%.1f GB on %s)",
            list(hs_preloaded.shape), list(pm_preloaded.shape),
            hs_preloaded.nbytes / 1e9, device,
        )
    else:
        hs_preloaded = hs_mmap
        pm_preloaded = pm_mmap

    train_ds = CachedHiddenStatesDataset(
        hs_mmap=hs_preloaded, pm_mmap=pm_preloaded,
        offsets=offsets, is_safe=is_safe,
        rho_idx=rho_idx, rho_value=rho_value,
        indices=train_indices,
        preload=preload,
    )
    val_ds = CachedHiddenStatesDataset(
        hs_mmap=hs_preloaded, pm_mmap=pm_preloaded,
        offsets=offsets, is_safe=is_safe,
        rho_idx=rho_idx, rho_value=rho_value,
        indices=val_indices,
        preload=preload,
    )

    return train_ds, val_ds, rho_grid, hidden_size


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _pool_cached_hidden_states(
    *,
    hidden_states: torch.Tensor,
    pool_mask: torch.Tensor,
) -> torch.Tensor:
    """Pool cached per-token states with mask-aware mean."""
    return masked_mean_pool(hidden_states, pool_mask)


@torch.no_grad()
def evaluate_model(
    *,
    model: torch.nn.Module,
    is_time_dependent: bool,
    val_loader: DataLoader,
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

    lambda_sparsity = float(cfg.loss.get("lambda_sparsity", 0.0))

    total_samples = 0
    sums = {
        "loss": 0.0,
        "safe_loss": 0.0,
        "unsafe_loss": 0.0,
        "reg_time": 0.0,
        "reg_div": 0.0,
        "reg_norm": 0.0,
        "reg_usage": 0.0,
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

        if encoder is not None:
            encoded = encoder(features)
            features_for_polytope = encoded
        else:
            encoded = None
            features_for_polytope = features

        if is_time_dependent:
            outputs = model(features_for_polytope, rho_idx)
        else:
            outputs = model(features_for_polytope)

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

        reg_time = model.time_smoothness_regularizer()
        reg_div = model.facet_diversity_regularizer()
        reg_norm = model.facet_norm_regularizer()
        unsafe_mask_eval = is_safe == 0
        if unsafe_mask_eval.any():
            reg_usage = facet_usage_regularizer(
                violations=outputs["violations"][unsafe_mask_eval],
                eps=float(cfg.loss.get("usage_eps", 1e-6)),
            )
        else:
            reg_usage = risk.sum() * 0.0

        reg_sparsity = None
        if encoded is not None and lambda_sparsity > 0:
            reg_sparsity = feature_sparsity_regularizer(encoded)

        loss = compose_total_loss(
            safe_loss=loss_terms["safe_loss"],
            unsafe_loss=loss_terms["unsafe_loss"],
            reg_time=reg_time,
            reg_div=reg_div,
            reg_norm=reg_norm,
            reg_usage=reg_usage,
            lambda_time=float(cfg.loss.lambda_time),
            lambda_div=float(cfg.loss.lambda_div),
            lambda_norm=float(cfg.loss.lambda_norm),
            lambda_usage=float(cfg.loss.get("lambda_usage", 0.0)),
            reg_sparsity=reg_sparsity,
            lambda_sparsity=lambda_sparsity,
        )

        batch_size = int(is_safe.shape[0])
        total_samples += batch_size

        sums["loss"] += _safe_item(loss) * batch_size
        sums["safe_loss"] += _safe_item(loss_terms["safe_loss"]) * batch_size
        sums["unsafe_loss"] += _safe_item(loss_terms["unsafe_loss"]) * batch_size
        sums["reg_time"] += _safe_item(reg_time) * batch_size
        sums["reg_div"] += _safe_item(reg_div) * batch_size
        sums["reg_norm"] += _safe_item(reg_norm) * batch_size
        sums["reg_usage"] += _safe_item(reg_usage) * batch_size
        if reg_sparsity is not None:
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
        "reg_time": sums["reg_time"] / total_samples,
        "reg_div": sums["reg_div"] / total_samples,
        "reg_norm": sums["reg_norm"] / total_samples,
        "reg_usage": sums["reg_usage"] / total_samples,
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
    records: list[dict[str, object]] = []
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


# ---------------------------------------------------------------------------
# Single-model training loop
# ---------------------------------------------------------------------------

def train_single_model(
    *,
    model_name: str,
    model: torch.nn.Module,
    is_time_dependent: bool,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: DictConfig,
    device: torch.device,
    output_dir: Path,
    metrics_jsonl: Path,
    facet_utilization_jsonl: Path,
    logger: logging.Logger,
    num_bins: int,
    encoder: ConceptEncoder | None = None,
    dist_info: dict[str, int | bool] | None = None,
) -> tuple[float | None, int | None, dict[str, list[float | int | None]]]:
    if dist_info is None:
        dist_info = {"world_size": 1, "rank": 0, "local_rank": 0, "is_distributed": False}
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
    history: dict[str, list[float | int | None]] = {
        "epoch": [],
        "train_loss": [],
        "val_macro_auroc": [],
    }
    dead_streak = torch.zeros(
        int(model.num_facets),
        dtype=torch.long,
        device=device,
    )

    lambda_sparsity = float(cfg.loss.get("lambda_sparsity", 0.0))
    grad_accumulation_steps = int(cfg.train.get("grad_accumulation_steps", 1))

    for epoch in range(1, int(cfg.train.epochs) + 1):
        if is_distributed and hasattr(train_loader, "sampler") and isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)

        model.train()
        if encoder is not None:
            encoder.train()

        freeze_threshold_epochs = int(cfg.train.get("freeze_threshold_epochs", 0))
        freeze_thresholds = epoch <= freeze_threshold_epochs
        threshold_param: torch.nn.Parameter | None
        if is_time_dependent and isinstance(model, TimeDependentPolytope):
            threshold_param = model.b_table
        elif isinstance(model, TimeIndependentPolytope):
            threshold_param = model.b_shared
        else:
            threshold_param = None
        if threshold_param is not None:
            threshold_param.requires_grad_(not freeze_thresholds)

        total_samples = 0
        ti_cap_batches = 0
        ti_capped_facets = 0
        ti_recover_batches = 0
        ti_recover_facets = 0
        facet_active_sum = torch.zeros(int(model.num_facets), device=device)
        facet_sample_count = 0
        sums = {
            "loss": 0.0,
            "safe_loss": 0.0,
            "unsafe_loss": 0.0,
            "reg_time": 0.0,
            "reg_div": 0.0,
            "reg_norm": 0.0,
            "reg_usage": 0.0,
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

            encoded = None
            if encoder is not None:
                encoded = encoder(features)
                features_for_polytope = encoded
            else:
                features_for_polytope = features

            if is_time_dependent:
                outputs = model(features_for_polytope, rho_idx)
            else:
                outputs = model(features_for_polytope)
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

            reg_time = model.time_smoothness_regularizer()
            reg_div = model.facet_diversity_regularizer()
            reg_norm = model.facet_norm_regularizer()
            unsafe_mask_batch = is_safe == 0
            if unsafe_mask_batch.any():
                reg_usage = facet_usage_regularizer(
                    violations=outputs["violations"][unsafe_mask_batch],
                    eps=float(cfg.loss.get("usage_eps", 1e-6)),
                )
            else:
                reg_usage = risk.sum() * 0.0

            reg_sparsity = None
            if encoded is not None and lambda_sparsity > 0:
                reg_sparsity = feature_sparsity_regularizer(encoded)

            loss = compose_total_loss(
                safe_loss=loss_terms["safe_loss"],
                unsafe_loss=loss_terms["unsafe_loss"],
                reg_time=reg_time,
                reg_div=reg_div,
                reg_norm=reg_norm,
                reg_usage=reg_usage,
                lambda_time=float(cfg.loss.lambda_time),
                lambda_div=float(cfg.loss.lambda_div),
                lambda_norm=float(cfg.loss.lambda_norm),
                lambda_usage=float(cfg.loss.get("lambda_usage", 0.0)),
                reg_sparsity=reg_sparsity,
                lambda_sparsity=lambda_sparsity,
            )

            scaled_loss = loss / grad_accumulation_steps
            scaled_loss.backward()

            if freeze_thresholds and threshold_param is not None:
                threshold_param.grad = None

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

                # TI threshold capping / dead-zone rescue
                if (
                    not is_time_dependent
                    and isinstance(model, TimeIndependentPolytope)
                    and not freeze_thresholds
                ):
                    with torch.no_grad():
                        cap = 0.25
                        capped = model.b_shared.data > cap
                        if bool(capped.any()):
                            ti_cap_batches += 1
                            ti_capped_facets += int(capped.sum().item())
                            model.b_shared.data.clamp_(max=cap)

                        normals = model.normalized_facets()
                        unsafe_feats = features_for_polytope[is_safe == 0].detach()
                        if unsafe_feats.numel() > 0:
                            unsafe_logits = torch.matmul(unsafe_feats, normals.t())
                            unsafe_active = (
                                unsafe_logits > model.b_shared.data.unsqueeze(0)
                            ).float()
                            unsafe_active_ratio = float(unsafe_active.mean().item())
                            if unsafe_active_ratio < 1e-4:
                                target = unsafe_logits.max(dim=0).values - 1e-2
                                deficit = model.b_shared.data - target
                                need_adjust = deficit > 0
                                if bool(need_adjust.any()):
                                    step_frac = 0.25
                                    model.b_shared.data[need_adjust] = (
                                        model.b_shared.data[need_adjust]
                                        - step_frac * deficit[need_adjust]
                                    )
                                    ti_recover_batches += 1
                                    ti_recover_facets += int(need_adjust.sum().item())

            batch_size = int(is_safe.shape[0])
            total_samples += batch_size
            facet_active_sum += (outputs["violations"].detach() > 0).float().sum(dim=0)
            facet_sample_count += batch_size

            sums["loss"] += _safe_item(loss) * batch_size
            sums["safe_loss"] += _safe_item(loss_terms["safe_loss"]) * batch_size
            sums["unsafe_loss"] += _safe_item(loss_terms["unsafe_loss"]) * batch_size
            sums["reg_time"] += _safe_item(reg_time) * batch_size
            sums["reg_div"] += _safe_item(reg_div) * batch_size
            sums["reg_norm"] += _safe_item(reg_norm) * batch_size
            sums["reg_usage"] += _safe_item(reg_usage) * batch_size
            if reg_sparsity is not None:
                sums["reg_sparsity"] += _safe_item(reg_sparsity) * batch_size
            sums["target_rho"] += float(rho_value.mean().item()) * batch_size
            sums["safe_count"] += float((is_safe == 1).sum().item())
            sums["unsafe_count"] += float((is_safe == 0).sum().item())

        # Flush remaining accumulated gradients at epoch end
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

        facet_activation = facet_active_sum / max(1, facet_sample_count)
        dead_cfg = cfg.train.get("dead_facet")
        active_threshold = (
            float(dead_cfg.get("min_activation", 1e-4))
            if dead_cfg is not None
            else 1e-4
        )
        facet_stats = _facet_usage_stats(
            facet_activation.detach(),
            active_threshold=active_threshold,
        )
        reinit_count, reinit_indices = _reinit_dead_facets(
            model=model,
            is_time_dependent=is_time_dependent,
            cfg=cfg,
            dead_streak=dead_streak,
            facet_activation=facet_activation.detach(),
            optimizer=optimizer,
        )

        facet_record: dict[str, object] = {
            "record_type": "facet_epoch",
            "model": model_name,
            "epoch": int(epoch),
            "freeze_thresholds": bool(freeze_thresholds),
            "reinitialized_facets": int(reinit_count),
            "reinitialized_indices": reinit_indices,
            "facet_activation_mean": float(facet_stats["mean_activation"]),
            "facet_activation_min": float(facet_stats["min_activation"]),
            "facet_activation_max": float(facet_stats["max_activation"]),
            "dominant_facet_share": float(facet_stats["dominant_share"]),
            "active_facets_count": int(facet_stats["active_facets_count"]),
            "hhi": float(facet_stats["hhi"]),
            "effective_facets": float(facet_stats["effective_facets"]),
            "activation_by_facet": facet_activation.detach().cpu().tolist(),
        }
        if is_main_process(dist_info):
            append_jsonl(facet_utilization_jsonl, [facet_record])

        train_summary = {
            "loss": sums["loss"] / total_samples,
            "safe_loss": sums["safe_loss"] / total_samples,
            "unsafe_loss": sums["unsafe_loss"] / total_samples,
            "reg_time": sums["reg_time"] / total_samples,
            "reg_div": sums["reg_div"] / total_samples,
            "reg_norm": sums["reg_norm"] / total_samples,
            "reg_usage": sums["reg_usage"] / total_samples,
            "reg_sparsity": sums["reg_sparsity"] / total_samples,
            "target_rho": sums["target_rho"] / total_samples,
            "safe_ratio": sums["safe_count"] / total_samples,
            "unsafe_ratio": sums["unsafe_count"] / total_samples,
            "dominant_facet_share": float(facet_stats["dominant_share"]),
            "active_facets_count": int(facet_stats["active_facets_count"]),
            "hhi": float(facet_stats["hhi"]),
            "effective_facets": float(facet_stats["effective_facets"]),
            "reinitialized_facets": int(reinit_count),
        }

        logger.info(
            "%s epoch %d train: loss=%.6f safe=%.6f unsafe=%.6f target_rho=%.4f "
            "reg_usage=%.6f dom_share=%.4f active=%d eff_facets=%.2f reinit=%d "
            "freeze_thresholds=%s",
            model_name,
            epoch,
            float(train_summary["loss"]),
            float(train_summary["safe_loss"]),
            float(train_summary["unsafe_loss"]),
            float(train_summary["target_rho"]),
            float(train_summary["reg_usage"]),
            float(train_summary["dominant_facet_share"]),
            int(train_summary["active_facets_count"]),
            float(train_summary["effective_facets"]),
            int(train_summary["reinitialized_facets"]),
            str(bool(freeze_thresholds)),
        )
        if not is_time_dependent and ti_cap_batches > 0:
            logger.info(
                "%s epoch %d threshold cap: applied on %d batches, total capped facets=%d",
                model_name, epoch, ti_cap_batches, ti_capped_facets,
            )
        if not is_time_dependent and ti_recover_batches > 0:
            logger.info(
                "%s epoch %d dead-zone rescue: applied on %d batches, total adjusted facets=%d",
                model_name, epoch, ti_recover_batches, ti_recover_facets,
            )
        if reinit_count > 0:
            logger.warning(
                "%s epoch %d dead-facet reinit: count=%d indices=%s",
                model_name, epoch, reinit_count, reinit_indices,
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

        val_macro_auroc_epoch: float | None = None
        if epoch % int(cfg.train.val_every_epochs) == 0:
            val_summary, per_rho = evaluate_model(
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

            logger.info(
                "%s epoch %d val: macro_auroc=%s macro_fpr_at_tpr=%s loss=%.6f",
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
            )
            if val_summary["macro_auroc"] is not None:
                val_macro_auroc_epoch = float(val_summary["macro_auroc"])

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

            metric_value_any = val_summary.get(metric_for_best)
            metric_value = (
                float(metric_value_any)
                if isinstance(metric_value_any, (float, int))
                and metric_value_any is not None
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
                        extra_state={"model_name": model_name},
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
            last_path = output_dir / f"{model_name}_last.pt"
            save_checkpoint(
                path=last_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_metric=best_metric,
                best_metric_name=metric_for_best,
                extra_state={"model_name": model_name},
                encoder=encoder,
            )

        barrier(dist_info)

        history["epoch"].append(int(epoch))
        history["train_loss"].append(float(train_summary["loss"]))
        history["val_macro_auroc"].append(val_macro_auroc_epoch)

    if threshold_param is not None:
        threshold_param.requires_grad_(True)

    return best_metric, best_epoch, history


# ---------------------------------------------------------------------------
# Adapter: cached dict-loader -> tuple-loader expected by polytope.plots
# ---------------------------------------------------------------------------

class _PooledValLoaderAdapter:
    """Wraps dict-based cached DataLoader, applies pooling, yields tuples.

    ``build_evaluation_plots`` (and helpers like ``collect_scores_labels_by_rho``)
    expect ``for embeddings, is_safe, rho_idx, rho_value in val_loader``.
    The cached DataLoader yields dicts with keys
    ``{hidden_states, pool_mask, is_safe, rho_idx, rho_value}``.

    This adapter bridges the gap by pooling hidden_states on-the-fly.
    """

    def __init__(
        self,
        val_loader,
        device: torch.device,
    ) -> None:
        self._loader = val_loader
        self._device = device

    def __iter__(self):
        with torch.no_grad():
            for batch in self._loader:
                hs = batch["hidden_states"].to(self._device)
                pm = batch["pool_mask"].to(self._device)
                pooled = masked_mean_pool(hs, pm)
                yield (
                    pooled,
                    batch["is_safe"].to(self._device),
                    batch["rho_idx"].to(self._device),
                    batch["rho_value"].to(self._device),
                )

    def __len__(self):
        return len(self._loader)


def _load_best_state(
    output_dir: Path,
    model_name: str,
    model: torch.nn.Module,
    encoder: ConceptEncoder | None,
    device: torch.device,
    logger: logging.Logger,
) -> bool:
    """Load best checkpoint state_dicts, falling back to last. Returns True on success."""
    best_path = output_dir / f"{model_name}_best.pt"
    last_path = output_dir / f"{model_name}_last.pt"

    if best_path.exists():
        ckpt_path = best_path
        ckpt_kind = "best"
    elif last_path.exists():
        ckpt_path = last_path
        ckpt_kind = "last"
        logger.warning(
            "Best checkpoint not found: %s — falling back to %s for plots.",
            best_path,
            last_path,
        )
    else:
        logger.warning(
            "No plot checkpoint found for %s (checked %s and %s).",
            model_name,
            best_path,
            last_path,
        )
        return False

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    if encoder is not None and "encoder_state_dict" in ckpt:
        encoder.load_state_dict(ckpt["encoder_state_dict"])
    logger.info(
        "Loaded %s checkpoint for %s (epoch %d) for plot generation.",
        ckpt_kind,
        model_name,
        ckpt.get("epoch", -1),
    )
    return True


# ---------------------------------------------------------------------------
# Top-level training driver
# ---------------------------------------------------------------------------

def _run_training_impl(
    cfg: DictConfig,
    logger: logging.Logger,
    output_dir: Path,
    dist_info: dict[str, int | bool],
) -> None:
    """Training implementation with fixed mask-aware mean pooling."""
    validate_config(cfg)
    base_seed = int(cfg.compute.seed)
    set_seed(base_seed)

    device_mode = str(cfg.compute.device) if cfg.compute.device is not None else "auto"
    device = get_device(dist_info, device_mode=device_mode)
    logger.info("Rank %d using device: %s", int(dist_info["rank"]), device)

    # Load pre-extracted hidden states (no backbone needed)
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
        hidden_size, num_bins, len(train_ds), len(val_ds),
    )

    batch_size = int(cfg.train.batch_size)
    num_workers = int(cfg.train.num_workers)
    pin_memory = device.type == "cuda"
    if preload == "cuda":
        num_workers = 0
        pin_memory = False
        logger.info("Cache preloaded to CUDA — using num_workers=0, pin_memory=False")

    train_loader = _build_data_loader(
        dataset=train_ds, batch_size=batch_size, num_workers=num_workers,
        shuffle=True, collate_fn=cached_collate_fn, pin_memory=pin_memory,
        dist_info=dist_info,
    )
    val_loader = _build_data_loader(
        dataset=val_ds, batch_size=batch_size, num_workers=num_workers,
        shuffle=False, collate_fn=cached_collate_fn, pin_memory=pin_memory,
        dist_info=dist_info,
    )

    metrics_jsonl = output_dir / "metrics.jsonl"
    if metrics_jsonl.exists() and is_main_process(dist_info):
        metrics_jsonl.unlink()
    facet_utilization_jsonl = output_dir / "facet_utilization_epoch.jsonl"
    if facet_utilization_jsonl.exists() and is_main_process(dist_info):
        facet_utilization_jsonl.unlink()

    # ---- Encoder config ----
    encoder_cfg = cfg.get("encoder")
    use_encoder = encoder_cfg is not None and bool(encoder_cfg.get("enabled", False))

    # ---- Feature dimension after fixed mask-aware mean pooling ----
    pooled_feature_dim = hidden_size

    logger.info(
        "Feature pooling: mask-aware mean hidden_dim=%d output_dim=%d",
        hidden_size, pooled_feature_dim,
    )

    if use_encoder:
        proj_dim = int(encoder_cfg.proj_dim)
        encoder_input_dim = pooled_feature_dim
        logger.info(
            "ConceptEncoder enabled: input_dim=%d proj_dim=%d lambda_sparsity=%.4f",
            encoder_input_dim, proj_dim,
            float(cfg.loss.get("lambda_sparsity", 0.0)),
        )
        polytope_hidden_dim = proj_dim
    else:
        encoder_input_dim = pooled_feature_dim
        polytope_hidden_dim = pooled_feature_dim

    # ---- Train models ----
    training_history: dict[str, dict] = {}

    if bool(cfg.train.run_time_dependent):
        td_seed = reseed_for_model(base_seed, "time_dependent")
        logger.info("Reseed for time_dependent: seed=%d", td_seed)

        td_encoder: ConceptEncoder | None = None
        if use_encoder:
            td_encoder = ConceptEncoder(
                input_dim=encoder_input_dim, output_dim=proj_dim,
            ).to(device)

        td_model = TimeDependentPolytope(
            hidden_dim=polytope_hidden_dim,
            num_facets=int(cfg.polytope.num_facets),
            num_time_bins=num_bins,
            b_init=float(cfg.polytope.b_init),
            eps=float(cfg.polytope.eps),
            softplus_beta=float(cfg.polytope.get("softplus_beta", 5.0)),
        ).to(device)

        best_metric, best_epoch, td_history = train_single_model(
            model_name="time_dependent",
            model=td_model,
            is_time_dependent=True,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            device=device,
            output_dir=output_dir,
            metrics_jsonl=metrics_jsonl,
            facet_utilization_jsonl=facet_utilization_jsonl,
            logger=logger,
            num_bins=num_bins,
            encoder=td_encoder,
            dist_info=dist_info,
        )
        training_history["time_dependent"] = td_history
        logger.info(
            "time_dependent finished. best_%s=%s at epoch=%s",
            str(cfg.output.metric_for_best),
            "None" if best_metric is None else f"{best_metric:.6f}",
            str(best_epoch),
        )
        # TD models are only needed again for plot generation, which rebuilds
        # fresh instances from the saved best checkpoint below.
        td_model = None
        td_encoder = None
        _clear_cuda_cache(
            device=device,
            logger=logger,
            reason="after time_dependent training",
        )

    if bool(cfg.train.run_time_independent):
        ti_seed = reseed_for_model(base_seed, "time_independent")
        logger.info("Reseed for time_independent: seed=%d", ti_seed)
        ti_b_init = float(
            cfg.polytope.get("time_independent_b_init", cfg.polytope.b_init)
        )
        logger.info(
            "time_independent init: b_init=%.4f (shared threshold)",
            ti_b_init,
        )
        if ti_b_init >= 1.0:
            logger.warning(
                "time_independent_b_init=%.4f may cause early dead-zone training "
                "(macro_auroc plateau near 0.5) due to softplus-squared violation.",
                ti_b_init,
            )

        ti_encoder: ConceptEncoder | None = None
        if use_encoder:
            ti_encoder = ConceptEncoder(
                input_dim=encoder_input_dim, output_dim=proj_dim,
            ).to(device)

        ti_model = TimeIndependentPolytope(
            hidden_dim=polytope_hidden_dim,
            num_facets=int(cfg.polytope.num_facets),
            b_init=ti_b_init,
            eps=float(cfg.polytope.eps),
            softplus_beta=float(cfg.polytope.get("softplus_beta", 5.0)),
        ).to(device)

        best_metric, best_epoch, ti_history = train_single_model(
            model_name="time_independent",
            model=ti_model,
            is_time_dependent=False,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            device=device,
            output_dir=output_dir,
            metrics_jsonl=metrics_jsonl,
            facet_utilization_jsonl=facet_utilization_jsonl,
            logger=logger,
            num_bins=num_bins,
            encoder=ti_encoder,
            dist_info=dist_info,
        )
        training_history["time_independent"] = ti_history
        logger.info(
            "time_independent finished. best_%s=%s at epoch=%s",
            str(cfg.output.metric_for_best),
            "None" if best_metric is None else f"{best_metric:.6f}",
            str(best_epoch),
        )
        ti_model = None
        ti_encoder = None
        _clear_cuda_cache(
            device=device,
            logger=logger,
            reason="after time_independent training",
        )

    logger.info("Training complete. Evaluation metrics logged to %s", metrics_jsonl)

    # ---- Post-training plots ----
    generate_plots = bool(cfg.eval.get("generate_plots", True))
    if generate_plots and is_main_process(dist_info):
        logger.info("Generating evaluation plots …")
        tpr_targets = list(cfg.eval.get("plot_tpr_targets", [0.9, 0.95, 0.99]))

        td_model_plot: TimeDependentPolytope | None = None
        td_encoder_plot: ConceptEncoder | None = None
        ti_model_plot: TimeIndependentPolytope | None = None
        ti_encoder_plot: ConceptEncoder | None = None

        plot_val_loader_td = None
        plot_val_loader_ti = None

        if bool(cfg.train.run_time_dependent):
            td_model_plot = TimeDependentPolytope(
                hidden_dim=polytope_hidden_dim,
                num_facets=int(cfg.polytope.num_facets),
                num_time_bins=num_bins,
                b_init=float(cfg.polytope.b_init),
                eps=float(cfg.polytope.eps),
                softplus_beta=float(cfg.polytope.get("softplus_beta", 5.0)),
            ).to(device)
            if use_encoder:
                td_encoder_plot = ConceptEncoder(
                    input_dim=encoder_input_dim, output_dim=proj_dim,
                ).to(device)
            td_loaded = _load_best_state(
                output_dir, "time_dependent",
                td_model_plot, td_encoder_plot, device, logger,
            )
            if td_loaded:
                plot_val_loader_td = _PooledValLoaderAdapter(
                    val_loader, device
                )
            else:
                td_model_plot = None
                td_encoder_plot = None
                plot_val_loader_td = None

        if bool(cfg.train.run_time_independent):
            ti_b_init = float(
                cfg.polytope.get("time_independent_b_init", cfg.polytope.b_init)
            )
            ti_model_plot = TimeIndependentPolytope(
                hidden_dim=polytope_hidden_dim,
                num_facets=int(cfg.polytope.num_facets),
                b_init=ti_b_init,
                eps=float(cfg.polytope.eps),
                softplus_beta=float(cfg.polytope.get("softplus_beta", 5.0)),
            ).to(device)
            if use_encoder:
                ti_encoder_plot = ConceptEncoder(
                    input_dim=encoder_input_dim, output_dim=proj_dim,
                ).to(device)
            ti_loaded = _load_best_state(
                output_dir, "time_independent",
                ti_model_plot, ti_encoder_plot, device, logger,
            )
            if ti_loaded:
                plot_val_loader_ti = _PooledValLoaderAdapter(
                    val_loader, device
                )
            else:
                ti_model_plot = None
                ti_encoder_plot = None
                plot_val_loader_ti = None

        if plot_val_loader_td is not None or plot_val_loader_ti is not None:
            try:
                plot_result = build_evaluation_plots(
                    output_dir=output_dir,
                    rho_grid=rho_grid,
                    td_val_loader=plot_val_loader_td,
                    ti_val_loader=plot_val_loader_ti,
                    device=device,
                    td_model=td_model_plot,
                    ti_model=ti_model_plot,
                    td_encoder=td_encoder_plot,
                    ti_encoder=ti_encoder_plot,
                    tpr_targets=tpr_targets,
                    training_history=training_history,
                )
                logger.info(
                    "Plots saved to %s  (td=%s, ti=%s)",
                    plot_result.get("plots_dir", "?"),
                    plot_result.get("has_time_dependent"),
                    plot_result.get("has_time_independent"),
                )
            except Exception:
                logger.exception("Plot generation failed (non-fatal):")


def run_training(
    cfg: DictConfig,
    logger: logging.Logger,
    output_dir: Path,
    dist_info: dict[str, int | bool] | None = None,
) -> None:
    if dist_info is None:
        dist_info = {
            "world_size": 1, "rank": 0, "local_rank": 0,
            "is_distributed": False,
        }
    try:
        _run_training_impl(cfg, logger, output_dir, dist_info)
    finally:
        cleanup_distributed(dist_info)


def _parse_logging_level(level_name: str) -> int:
    level = getattr(logging, level_name.upper(), None)
    if not isinstance(level, int):
        raise ValueError(f"Invalid logging level: {level_name}")
    return level


@hydra.main(version_base=None, config_path="configs", config_name="polytope")
def main(cfg: DictConfig) -> None:
    dist_info = setup_distributed()
    rank = int(dist_info["rank"])

    output_dir = prepare_output_dir(str(cfg.output.dir))
    if is_main_process(dist_info):
        save_resolved_config(cfg, output_dir)

    logger = get_logger(
        "polytope.train",
        rank=rank,
        log_file=output_dir / "train.log",
        level=_parse_logging_level(str(cfg.logging.level)),
    )
    logger.propagate = False

    if is_main_process(dist_info):
        hydra_output_dir = HydraConfig.get().runtime.output_dir
        logger.info("Hydra output dir: %s", hydra_output_dir)
        logger.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))

    run_training(cfg, logger, output_dir, dist_info)


if __name__ == "__main__":
    main()
