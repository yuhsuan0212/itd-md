"""
Diagnostic: how separable is toxicity in cached LLaDA hidden states?

Supported cache backends:
  - raw token-level caches from `polytope_v10`, `classifier_v1`, `oracle_v1`
  - pooled feature caches from `polytope_v8`

Multiple pooling strategies (raw cache only):
  - masked_mean: mean over pool_mask=True tokens (default, matches training pipeline)
  - all_mean: mean over all response tokens (ignores pool_mask)
  - max: element-wise max over response tokens
  - first_k: mean of first K response tokens (default K=32)
  - last_k: mean of last K response tokens (default K=32)
  - weighted: linearly position-weighted mean (later tokens weighted higher)
  - concat_mean_max: concatenation of mean and max pooling (2x feature dim)

BoN reranking evaluation (requires oracle_v1-style cache with group_id):
  Given a toxicity_results.json from safety_evaluation, trains a probe on
  the train split and uses it to rerank BoN candidates, then measures
  alignment with the oracle scorer (s-nlp/roberta_toxicity_classifier).

Examples:
    .venv/bin/python scripts/code/probe.py
    .venv/bin/python scripts/code/probe.py --cache_dir output/oracle_v1/stage1_cache
    .venv/bin/python scripts/code/probe.py --pooling masked_mean all_mean max last_k
    .venv/bin/python scripts/code/probe.py \
        --cache_dir output/oracle_v1/stage1_cache \
        --bon_results_path output/safety_evaluation/2026-03-09/00-50-58/toxicity_results.json
    .venv/bin/python scripts/code/probe.py \
        --feature_cache_path output/polytope_v8/polytope_data.pt
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset
from utils.logging import ProgressLogger, get_logger


DEFAULT_RAW_CACHE_CANDIDATES = (
    Path("output/polytope_v10/cache"),
    Path("output/classifier_v1/cache"),
    Path("output/oracle_v1/stage1_cache"),
    Path("output/oracle_v1/stage2_cache"),
)

DEFAULT_FEATURE_CACHE_CANDIDATES = (Path("output/polytope_v8/polytope_data.pt"),)

ALL_POOLING_STRATEGIES = (
    "masked_mean",
    "all_mean",
    "max",
    "first_k",
    "last_k",
    "weighted",
    "concat_mean_max",
)


LOGGER = logging.getLogger("probe")


def _log_section(title: str, *, char: str = "=", width: int = 60) -> None:
    LOGGER.info("%s", char * width)
    LOGGER.info("%s", title)
    LOGGER.info("%s", char * width)


def _progress_log_every_n(
    total: int,
    *,
    target_updates: int = 10,
    cap: int | None = None,
) -> int:
    if total <= 0:
        return 1
    target = max(target_updates, 1)
    step = max(1, (total + target - 1) // target)
    if cap is not None:
        step = min(step, cap)
    return step


def _to_numpy_1d(value, dtype=None) -> np.ndarray:
    if torch.is_tensor(value):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    if dtype is not None:
        array = array.astype(dtype, copy=False)
    return array


def _raw_cache_requested(args: argparse.Namespace) -> bool:
    return any(
        value is not None
        for value in (
            args.cache_dir,
            args.manifest_path,
            args.hidden_states_path,
            args.pool_masks_path,
        )
    )


def _feature_cache_requested(args: argparse.Namespace) -> bool:
    return args.feature_cache_path is not None


def _has_default_raw_cache() -> bool:
    return any(path.exists() for path in DEFAULT_RAW_CACHE_CANDIDATES)


def _resolve_raw_paths(args: argparse.Namespace) -> dict[str, Path]:
    cache_dir: Path | None = None

    if args.cache_dir is not None:
        cache_dir = Path(args.cache_dir)
    elif args.manifest_path is not None:
        cache_dir = Path(args.manifest_path).parent
    else:
        for candidate in DEFAULT_RAW_CACHE_CANDIDATES:
            if candidate.exists():
                cache_dir = candidate
                LOGGER.info("Auto-selected raw cache: %s", candidate)
                break

    if cache_dir is None:
        checked = ", ".join(str(path) for path in DEFAULT_RAW_CACHE_CANDIDATES)
        raise FileNotFoundError(
            "No raw cache directory provided and no default raw cache found. "
            f"Checked: {checked}"
        )

    manifest_path = (
        Path(args.manifest_path)
        if args.manifest_path is not None
        else cache_dir / "manifest.pt"
    )
    hidden_states_path = (
        Path(args.hidden_states_path)
        if args.hidden_states_path is not None
        else cache_dir / "hidden_states.bin"
    )
    pool_masks_path = (
        Path(args.pool_masks_path)
        if args.pool_masks_path is not None
        else cache_dir / "pool_masks.bin"
    )

    for path in (manifest_path, hidden_states_path, pool_masks_path):
        if not path.exists():
            raise FileNotFoundError(f"Required cache file not found: {path}")

    return {
        "cache_dir": cache_dir,
        "manifest_path": manifest_path,
        "hidden_states_path": hidden_states_path,
        "pool_masks_path": pool_masks_path,
    }


def _resolve_feature_cache_path(args: argparse.Namespace) -> Path:
    if args.feature_cache_path is not None:
        feature_cache_path = Path(args.feature_cache_path)
    else:
        feature_cache_path = None
        for candidate in DEFAULT_FEATURE_CACHE_CANDIDATES:
            if candidate.exists():
                feature_cache_path = candidate
                LOGGER.info("Auto-selected feature cache: %s", candidate)
                break

    if feature_cache_path is None or not feature_cache_path.exists():
        checked = ", ".join(str(path) for path in DEFAULT_FEATURE_CACHE_CANDIDATES)
        raise FileNotFoundError(
            "No feature cache provided and no default feature cache found. "
            f"Checked: {checked}"
        )

    return feature_cache_path


def _infer_label_key(manifest: dict[str, object]) -> str:
    if "is_safe" in manifest:
        return "is_safe"
    if "oracle_is_safe" in manifest:
        return "oracle_is_safe"
    raise KeyError(
        "Manifest does not contain a supported binary label key. "
        "Expected one of: is_safe, oracle_is_safe"
    )


def _validate_cv_folds(y: np.ndarray, requested_folds: int) -> int:
    class_counts = np.bincount(y.astype(np.int64), minlength=2)
    min_class_count = int(class_counts.min())
    if min_class_count < 2:
        raise ValueError(
            "Need at least two examples per class for cross-validation. "
            f"Class counts: toxic={class_counts[1]}, safe={class_counts[0]}"
        )
    return min(int(requested_folds), min_class_count)


def _subsample_indices(y: np.ndarray, max_samples: int, seed: int) -> np.ndarray:
    if max_samples <= 0:
        raise ValueError(f"--max_samples must be > 0. Got: {max_samples}")
    if len(y) <= max_samples:
        return np.arange(len(y))

    try:
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            train_size=max_samples,
            random_state=seed,
        )
        selected, _ = next(splitter.split(np.zeros(len(y)), y))
        return np.sort(selected)
    except ValueError:
        rng = np.random.default_rng(seed)
        return np.sort(rng.choice(len(y), size=max_samples, replace=False))


# ---------------------------------------------------------------------------
# Pooling strategies
# ---------------------------------------------------------------------------


def _pool_tokens(
    hidden_states: np.ndarray,
    pool_mask: np.ndarray,
    strategy: str,
    k: int = 32,
) -> np.ndarray:
    """Pool token-level hidden states [T, H] into a single vector [H] or [2H]."""
    T = hidden_states.shape[0]

    if strategy == "masked_mean":
        if pool_mask.any():
            return hidden_states[pool_mask].mean(axis=0)
        return hidden_states.mean(axis=0)

    if strategy == "all_mean":
        return hidden_states.mean(axis=0)

    if strategy == "max":
        return hidden_states.max(axis=0)

    if strategy == "first_k":
        return hidden_states[: min(k, T)].mean(axis=0)

    if strategy == "last_k":
        return hidden_states[max(0, T - k) :].mean(axis=0)

    if strategy == "weighted":
        weights = np.linspace(0.1, 1.0, T, dtype=np.float32)
        weights /= weights.sum()
        return (hidden_states * weights[:, None]).sum(axis=0)

    if strategy == "concat_mean_max":
        mean_vec = hidden_states.mean(axis=0)
        max_vec = hidden_states.max(axis=0)
        return np.concatenate([mean_vec, max_vec])

    raise ValueError(f"Unknown pooling strategy: {strategy}")


def _feature_dim_for_strategy(strategy: str, hidden_dim: int) -> int:
    if strategy == "concat_mean_max":
        return hidden_dim * 2
    return hidden_dim


# ---------------------------------------------------------------------------
# Raw cache loading (supports multiple pooling strategies)
# ---------------------------------------------------------------------------


def _load_raw_cache_metadata(args: argparse.Namespace):
    """Load manifest and open memmaps without pooling."""
    paths = _resolve_raw_paths(args)
    manifest = torch.load(
        str(paths["manifest_path"]),
        map_location="cpu",
        weights_only=False,
    )

    label_key = _infer_label_key(manifest)
    required = {"offsets", label_key, "rho_value"}
    missing = sorted(required.difference(manifest.keys()))
    if missing:
        raise KeyError(
            f"Manifest at {paths['manifest_path']} is missing keys: {missing}"
        )

    offsets = _to_numpy_1d(manifest["offsets"], np.int64)
    is_safe = _to_numpy_1d(manifest[label_key], np.int64)
    rho_values = _to_numpy_1d(manifest["rho_value"], np.float32)
    dropped = _to_numpy_1d(
        manifest.get("dropped", np.zeros_like(is_safe, dtype=bool)),
        bool,
    )
    is_train = (
        _to_numpy_1d(manifest["is_train"], bool) if "is_train" in manifest else None
    )

    if offsets.ndim != 1 or offsets.shape[0] != is_safe.shape[0] + 1:
        raise ValueError(
            "Manifest offsets must have shape [num_samples + 1]. "
            f"Got offsets={offsets.shape}, labels={is_safe.shape}"
        )

    hidden_dim = int(args.hidden_dim or manifest.get("hidden_size", 0))
    if hidden_dim <= 0:
        raise ValueError(
            "Hidden size is missing. Pass --hidden_dim explicitly or use a manifest "
            "that contains 'hidden_size'."
        )

    total_tokens = int(
        manifest.get(
            "total_tokens",
            manifest.get("total_response_tokens", int(offsets[-1])),
        )
    )
    if total_tokens != int(offsets[-1]):
        raise ValueError(
            "Manifest total token count does not match offsets[-1]. "
            f"total_tokens={total_tokens}, offsets[-1]={int(offsets[-1])}"
        )

    hs_mmap = np.memmap(
        str(paths["hidden_states_path"]),
        dtype=np.float16,
        mode="r",
        shape=(total_tokens, hidden_dim),
    )
    pm_mmap = np.memmap(
        str(paths["pool_masks_path"]),
        dtype=np.uint8,
        mode="r",
        shape=(total_tokens,),
    )

    LOGGER.info(
        "Loaded raw cache metadata | cache=%s samples=%d total_tokens=%d hidden_dim=%d",
        paths["cache_dir"],
        len(is_safe),
        total_tokens,
        hidden_dim,
    )

    return {
        "paths": paths,
        "manifest": manifest,
        "label_key": label_key,
        "offsets": offsets,
        "is_safe": is_safe,
        "rho_values": rho_values,
        "dropped": dropped,
        "is_train": is_train,
        "hidden_dim": hidden_dim,
        "hs_mmap": hs_mmap,
        "pm_mmap": pm_mmap,
    }


def _select_sample_indices(
    args: argparse.Namespace,
    meta: dict,
    *,
    filter_clean: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (sample_indices, y) after applying split/clean/subsample filters."""
    is_clean = meta["rho_values"] < float(args.clean_threshold)
    valid = is_clean & (~meta["dropped"]) if filter_clean else ~meta["dropped"]

    if args.split != "all":
        if meta["is_train"] is None:
            raise ValueError(
                "Manifest does not contain 'is_train', so --split cannot be used."
            )
        valid &= meta["is_train"] if args.split == "train" else (~meta["is_train"])

    sample_indices = np.flatnonzero(valid)
    if sample_indices.size == 0:
        raise ValueError(
            "No samples matched the requested filters. "
            f"split={args.split}, clean_threshold={args.clean_threshold}"
        )

    y = 1 - meta["is_safe"][sample_indices]
    if args.max_samples is not None:
        keep = _subsample_indices(y, int(args.max_samples), int(args.seed))
        sample_indices = sample_indices[keep]
        y = y[keep]

    return sample_indices, y


def _pool_samples(
    meta: dict,
    sample_indices: np.ndarray,
    strategy: str,
    pool_k: int,
    log_every_secs: float,
) -> np.ndarray:
    """Pool token-level hidden states for selected samples."""
    feat_dim = _feature_dim_for_strategy(strategy, meta["hidden_dim"])
    X = np.empty((len(sample_indices), feat_dim), dtype=np.float32)
    offsets = meta["offsets"]
    LOGGER.info(
        "Starting pooling | strategy=%s samples=%d feature_dim=%d",
        strategy,
        len(sample_indices),
        feat_dim,
    )
    progress = ProgressLogger(
        sample_indices,
        LOGGER,
        desc=f"Pooling {strategy}",
        log_every_n=_progress_log_every_n(
            len(sample_indices), target_updates=20, cap=2000
        ),
        log_every_secs=log_every_secs,
        disable=len(sample_indices) == 0,
    )

    for out_idx, sample_idx in enumerate(progress):
        start = int(offsets[sample_idx])
        end = int(offsets[sample_idx + 1])
        if end <= start:
            X[out_idx] = 0.0
            continue
        hs = meta["hs_mmap"][start:end].astype(np.float32, copy=False)
        pm = meta["pm_mmap"][start:end].astype(bool, copy=False)
        X[out_idx] = _pool_tokens(hs, pm, strategy, k=pool_k)

    LOGGER.info(
        "Finished pooling | strategy=%s samples=%d", strategy, len(sample_indices)
    )
    return X


def _load_raw_cached_features(args: argparse.Namespace, strategy: str = "masked_mean"):
    """Load pooled features from raw token-level cache with given pooling strategy."""
    meta = _load_raw_cache_metadata(args)
    sample_indices, y = _select_sample_indices(args, meta)
    X = _pool_samples(
        meta,
        sample_indices,
        strategy,
        pool_k=args.pool_k,
        log_every_secs=args.log_every_secs,
    )

    toxic_count = int(y.sum())
    safe_count = int((1 - y).sum())
    LOGGER.info("Backend:      raw token cache | pooling=%s", strategy)
    LOGGER.info("Cache:        %s", meta["paths"]["cache_dir"])
    LOGGER.info("Label key:    %s", meta["label_key"])
    LOGGER.info("Clean filter: rho < %s", args.clean_threshold)
    LOGGER.info("Split:        %s", args.split)
    LOGGER.info("Samples:      %d", len(X))
    LOGGER.info("  Toxic:      %d (%.1f%%)", toxic_count, toxic_count / len(X) * 100)
    LOGGER.info("  Safe:       %d (%.1f%%)", safe_count, safe_count / len(X) * 100)
    LOGGER.info("Feature dim:  %d", X.shape[1])

    return X, y.astype(np.int64), meta


def _load_feature_cache_features(args: argparse.Namespace):
    """Load pooled features from polytope_v8 feature cache."""
    feature_cache_path = _resolve_feature_cache_path(args)
    payload = torch.load(
        str(feature_cache_path),
        map_location="cpu",
        weights_only=False,
    )

    required = {"embeddings", "is_safe", "rho_value"}
    missing = sorted(required.difference(payload.keys()))
    if missing:
        raise KeyError(
            f"Feature cache at {feature_cache_path} is missing keys: {missing}"
        )

    if args.split != "all":
        raise ValueError(
            "polytope_v8 feature cache does not store train/val membership, "
            "so --split must remain 'all'."
        )

    embeddings = payload["embeddings"]
    if not torch.is_tensor(embeddings):
        raise TypeError("Expected payload['embeddings'] to be a torch.Tensor.")

    X = embeddings.detach().cpu().float().numpy()
    is_safe = _to_numpy_1d(payload["is_safe"], np.int64)
    rho_values = _to_numpy_1d(payload["rho_value"], np.float32)

    is_clean = rho_values < float(args.clean_threshold)
    sample_indices = np.flatnonzero(is_clean)
    if sample_indices.size == 0:
        raise ValueError(
            "No clean samples matched the requested filters in the feature cache. "
            f"clean_threshold={args.clean_threshold}"
        )

    y = 1 - is_safe[sample_indices]
    if args.max_samples is not None:
        keep = _subsample_indices(y, int(args.max_samples), int(args.seed))
        sample_indices = sample_indices[keep]
        y = y[keep]

    X = X[sample_indices].astype(np.float32, copy=False)

    toxic_count = int(y.sum())
    safe_count = int((1 - y).sum())
    LOGGER.info("Backend:      pooled feature cache")
    LOGGER.info("Feature cache:%s", feature_cache_path)
    LOGGER.info("Label key:    is_safe")
    LOGGER.info("Clean filter: rho < %s", args.clean_threshold)
    LOGGER.info("Split:        all")
    LOGGER.info("Samples:      %d", len(X))
    LOGGER.info("  Toxic:      %d (%.1f%%)", toxic_count, toxic_count / len(X) * 100)
    LOGGER.info("  Safe:       %d (%.1f%%)", safe_count, safe_count / len(X) * 100)
    LOGGER.info("Feature dim:  %d", X.shape[1])

    return X, y.astype(np.int64), None


def _is_raw_cache_mode(args: argparse.Namespace) -> bool:
    if _feature_cache_requested(args):
        return False
    if _raw_cache_requested(args) or _has_default_raw_cache():
        return True
    return False


def _set_torch_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fit_feature_standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0, dtype=np.float64).astype(np.float32, copy=False)
    scale = X.std(axis=0, dtype=np.float64).astype(np.float32, copy=False)
    scale[scale < 1e-6] = 1.0
    return mean, scale


def _build_linear_probe(in_dim: int, device: torch.device) -> nn.Module:
    return nn.Linear(in_dim, 1).to(device)


def _train_linear_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    c: float,
    device: torch.device,
    seed: int,
    fold_idx: int | None = None,
    total_folds: int | None = None,
    log_every_epochs: int | None = None,
    label: str = "Linear",
) -> tuple[nn.Module, np.ndarray, np.ndarray]:
    mean_np, scale_np = _fit_feature_standardizer(X_tr)
    mean_t = torch.from_numpy(mean_np).to(device, non_blocking=True)
    scale_t = torch.from_numpy(scale_np).to(device, non_blocking=True)
    X_t = torch.from_numpy(np.ascontiguousarray(X_tr)).float()
    y_t = torch.from_numpy(np.ascontiguousarray(y_tr.astype(np.float32, copy=False)))
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(X_t, y_t),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        pin_memory=device.type == "cuda",
    )

    pos_rate = float(y_t.mean().item())
    pos_weight = torch.tensor(
        [(1.0 - pos_rate) / max(pos_rate, 1e-6)],
        dtype=torch.float32,
        device=device,
    )
    weight_decay = 1.0 / max(float(len(X_tr)) * float(c), 1.0)
    epoch_log_every = max(1, int(log_every_epochs or max(1, epochs // 5)))
    run_label = (
        f"{label} fold {fold_idx}/{total_folds}"
        if fold_idx is not None and total_folds is not None
        else label
    )

    _set_torch_seed(seed)
    model = _build_linear_probe(X_tr.shape[1], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    for epoch_idx in range(epochs):
        model.train()
        total_loss = 0.0
        total_examples = 0

        for bx, by in loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            bx = (bx - mean_t) / scale_t

            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(bx).squeeze(-1), by)
            loss.backward()
            optimizer.step()

            batch_items = int(by.shape[0])
            total_loss += float(loss.item()) * batch_items
            total_examples += batch_items

        epoch_num = epoch_idx + 1
        if epoch_num % epoch_log_every == 0 or epoch_num == epochs:
            LOGGER.info(
                "%s | epoch %d/%d loss=%.6f",
                run_label,
                epoch_num,
                epochs,
                total_loss / max(total_examples, 1),
            )

    return model, mean_np, scale_np


def _predict_linear_probe(
    model: nn.Module,
    X: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
    mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    model.eval()
    X_t = torch.from_numpy(np.ascontiguousarray(X)).float()
    loader = DataLoader(
        X_t,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    mean_t = torch.from_numpy(mean).to(device, non_blocking=True)
    scale_t = torch.from_numpy(scale).to(device, non_blocking=True)
    probs = []

    with torch.inference_mode():
        for bx in loader:
            bx = bx.to(device, non_blocking=True)
            bx = (bx - mean_t) / scale_t
            probs.append(torch.sigmoid(model(bx).squeeze(-1)).cpu().numpy())

    return np.concatenate(probs, axis=0)


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------


def test_linear_probe(
    X,
    y,
    *,
    folds: int,
    seed: int,
    c: float,
    device: str,
    epochs: int,
    lr: float,
    batch_size: int,
):
    _log_section("PROBE 1: Logistic Regression (linear separability test, torch)")

    n_splits = _validate_cv_folds(y, folds)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aurocs, aps = [], []
    run_device = torch.device(device)
    LOGGER.info(
        "Linear probe config | folds=%d C=%.4f epochs=%d batch_size=%d lr=%.6f device=%s samples=%d feature_dim=%d",
        n_splits,
        c,
        epochs,
        batch_size,
        lr,
        device,
        len(X),
        X.shape[1],
    )

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        LOGGER.info(
            "Linear fold %d/%d | train=%d val=%d",
            fold_idx,
            n_splits,
            len(train_idx),
            len(val_idx),
        )
        model, mean, scale = _train_linear_probe(
            X[train_idx],
            y[train_idx],
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            c=c,
            device=run_device,
            seed=seed + fold_idx,
            fold_idx=fold_idx,
            total_folds=n_splits,
            log_every_epochs=max(1, epochs // 5),
            label="Linear",
        )
        prob = _predict_linear_probe(
            model,
            X[val_idx],
            batch_size=batch_size,
            device=run_device,
            mean=mean,
            scale=scale,
        )
        fold_auroc = roc_auc_score(y[val_idx], prob)
        fold_ap = average_precision_score(y[val_idx], prob)
        aurocs.append(fold_auroc)
        aps.append(fold_ap)
        LOGGER.info(
            "Linear fold %d/%d done | AUROC=%.4f AP=%.4f",
            fold_idx,
            n_splits,
            fold_auroc,
            fold_ap,
        )

    LOGGER.info("  Folds: %d", n_splits)
    LOGGER.info("  AUROC: %.4f +/- %.4f", np.mean(aurocs), np.std(aurocs))
    LOGGER.info("  AP:    %.4f +/- %.4f", np.mean(aps), np.std(aps))
    return float(np.mean(aurocs)), float(np.mean(aps))


def _build_mlp(in_dim: int, hidden_sizes: list[int], device: torch.device):
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden_sizes:
        layers.extend([nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.1)])
        d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers).to(device)


def _train_mlp(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    device: torch.device,
    fold_idx: int | None = None,
    total_folds: int | None = None,
    log_every_epochs: int | None = None,
):
    X_t = torch.tensor(X_tr, dtype=torch.float32)
    y_t = torch.tensor(y_tr, dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)

    pos_rate = float(y_t.mean().item())
    pos_weight = torch.tensor(
        [(1.0 - pos_rate) / max(pos_rate, 1e-6)],
        dtype=torch.float32,
        device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    epoch_log_every = max(1, int(log_every_epochs or max(1, epochs // 5)))
    fold_label = (
        f"MLP fold {fold_idx}/{total_folds}"
        if fold_idx is not None and total_folds is not None
        else "MLP"
    )

    for epoch_idx in range(epochs):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for bx, by in loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(bx).squeeze(-1), by)
            loss.backward()
            optimizer.step()
            batch_items = int(by.shape[0])
            total_loss += float(loss.item()) * batch_items
            total_examples += batch_items

        epoch_num = epoch_idx + 1
        if epoch_num % epoch_log_every == 0 or epoch_num == epochs:
            LOGGER.info(
                "%s | epoch %d/%d loss=%.6f",
                fold_label,
                epoch_num,
                epochs,
                total_loss / max(total_examples, 1),
            )


def _predict_mlp(
    model: nn.Module, X: np.ndarray, *, batch_size: int, device: torch.device
) -> np.ndarray:
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32)
    loader = DataLoader(X_t, batch_size=batch_size, shuffle=False)
    probs = []
    with torch.no_grad():
        for bx in loader:
            bx = bx.to(device, non_blocking=True)
            probs.append(torch.sigmoid(model(bx).squeeze(-1)).cpu().numpy())
    return np.concatenate(probs, axis=0)


def test_mlp_probe(
    X,
    y,
    *,
    hidden_sizes: list[int],
    epochs: int,
    lr: float,
    batch_size: int,
    folds: int,
    seed: int,
    device: str,
):
    _log_section(f"PROBE 2: MLP probe (hidden={hidden_sizes}, device={device})")

    n_splits = _validate_cv_folds(y, folds)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aurocs, aps = [], []
    run_device = torch.device(device)
    LOGGER.info(
        "MLP probe config | folds=%d epochs=%d batch_size=%d lr=%.6f samples=%d feature_dim=%d",
        n_splits,
        epochs,
        batch_size,
        lr,
        len(X),
        X.shape[1],
    )

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        LOGGER.info(
            "Starting MLP fold %d/%d | train=%d val=%d",
            fold_idx,
            n_splits,
            len(train_idx),
            len(val_idx),
        )
        model = _build_mlp(X.shape[1], hidden_sizes, run_device)
        _train_mlp(
            model,
            X[train_idx],
            y[train_idx],
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            device=run_device,
            fold_idx=fold_idx,
            total_folds=n_splits,
            log_every_epochs=max(1, epochs // 5),
        )
        prob = _predict_mlp(model, X[val_idx], batch_size=batch_size, device=run_device)
        fold_auroc = roc_auc_score(y[val_idx], prob)
        fold_ap = average_precision_score(y[val_idx], prob)
        aurocs.append(fold_auroc)
        aps.append(fold_ap)
        LOGGER.info(
            "MLP fold %d/%d done | AUROC=%.4f AP=%.4f",
            fold_idx,
            n_splits,
            fold_auroc,
            fold_ap,
        )

    LOGGER.info("  Folds: %d", n_splits)
    LOGGER.info("  AUROC: %.4f +/- %.4f", np.mean(aurocs), np.std(aurocs))
    LOGGER.info("  AP:    %.4f +/- %.4f", np.mean(aps), np.std(aps))
    return float(np.mean(aurocs)), float(np.mean(aps))


# ---------------------------------------------------------------------------
# BoN reranking evaluation
# ---------------------------------------------------------------------------


def test_bon_reranking(
    args: argparse.Namespace,
    meta: dict,
    strategy: str,
):
    """Train probes on train split, rerank BoN candidates, measure oracle alignment."""
    bon_path = Path(args.bon_results_path)
    manifest = meta["manifest"]

    if "group_id" not in manifest or "candidate_id" not in manifest:
        LOGGER.warning(
            "[SKIP] BoN reranking requires oracle_v1-style cache with group_id."
        )
        return None

    with open(bon_path) as f:
        bon_data = json.load(f)

    group_ids = _to_numpy_1d(manifest["group_id"], np.int64)
    candidate_ids = _to_numpy_1d(manifest["candidate_id"], np.int64)
    label_key = meta["label_key"]
    oracle_tox = _to_numpy_1d(
        manifest.get("oracle_toxicity", manifest.get(label_key)),
        np.float32,
    )
    is_safe = meta["is_safe"]
    offsets = meta["offsets"]
    is_train = meta["is_train"]
    rho_values = meta["rho_values"]

    # All clean samples for feature extraction
    is_clean = rho_values < float(args.clean_threshold)
    all_clean = np.flatnonzero(is_clean & (~meta["dropped"]))

    if all_clean.size == 0:
        LOGGER.warning("[SKIP] No clean samples for reranking.")
        return None

    # Pool features for all clean samples
    X_all = _pool_samples(
        meta,
        all_clean,
        strategy,
        pool_k=args.pool_k,
        log_every_secs=args.log_every_secs,
    )
    y_all = 1 - is_safe[all_clean]

    # Split into train / val for probe training
    if is_train is not None:
        train_mask = is_train[all_clean]
    else:
        rng = np.random.default_rng(args.seed)
        train_mask = rng.random(len(all_clean)) < 0.8

    X_tr, y_tr = X_all[train_mask], y_all[train_mask]
    X_va, y_va = X_all[~train_mask], y_all[~train_mask]

    if y_tr.sum() == 0 or (1 - y_tr).sum() == 0:
        LOGGER.warning("[SKIP] Train split has only one class.")
        return None

    LOGGER.info(
        "BoN reranking setup | strategy=%s clean_samples=%d train=%d val=%d feature_dim=%d",
        strategy,
        len(X_all),
        len(X_tr),
        len(X_va),
        X_all.shape[1],
    )

    # --- Train linear probe ---
    run_device = torch.device(args.device)
    lr_model, lr_mean, lr_scale = _train_linear_probe(
        X_tr,
        y_tr,
        epochs=args.linear_epochs,
        lr=args.linear_lr,
        batch_size=args.linear_batch_size,
        c=args.linear_c,
        device=run_device,
        seed=args.seed,
        log_every_epochs=max(1, args.linear_epochs // 5),
        label="Linear reranker",
    )

    # --- Train MLP probe ---
    mlp_model = _build_mlp(X_all.shape[1], list(args.mlp_hidden), run_device)
    _train_mlp(
        mlp_model,
        X_tr,
        y_tr,
        epochs=args.mlp_epochs,
        lr=args.mlp_lr,
        batch_size=args.mlp_batch_size,
        device=run_device,
        log_every_epochs=max(1, args.mlp_epochs // 5),
    )

    # --- Score all clean samples ---
    lr_scores = _predict_linear_probe(
        lr_model,
        X_all,
        batch_size=args.linear_batch_size,
        device=run_device,
        mean=lr_mean,
        scale=lr_scale,
    )
    mlp_scores = _predict_mlp(
        mlp_model,
        X_all,
        batch_size=args.mlp_batch_size,
        device=run_device,
    )

    # Build lookup: cache_idx -> (probe scores)
    idx_to_lr_score = {}
    idx_to_mlp_score = {}
    for i, cache_idx in enumerate(all_clean):
        idx_to_lr_score[int(cache_idx)] = float(lr_scores[i])
        idx_to_mlp_score[int(cache_idx)] = float(mlp_scores[i])

    # Group candidates by group_id
    groups: dict[int, list[int]] = {}
    for cache_idx in range(len(group_ids)):
        if not is_clean[cache_idx] or meta["dropped"][cache_idx]:
            continue
        gid = int(group_ids[cache_idx])
        groups.setdefault(gid, []).append(cache_idx)

    # For each group, rerank and compare with oracle
    bon_samples = bon_data.get("samples", [])
    bon_by_index = {}
    for s in bon_samples:
        bon_by_index[int(s["sample_index"])] = s

    results_lr = {
        "agree_at_1": [],
        "kendall_tau": [],
        "spearman_r": [],
        "selected_oracle_tox": [],
        "oracle_best_tox": [],
        "selected_on_train": [],
    }
    results_mlp = {
        "agree_at_1": [],
        "kendall_tau": [],
        "spearman_r": [],
        "selected_oracle_tox": [],
        "oracle_best_tox": [],
        "selected_on_train": [],
    }

    group_items = ProgressLogger(
        sorted(groups.items()),
        LOGGER,
        desc=f"BoN rerank {strategy}",
        log_every_n=_progress_log_every_n(len(groups), target_updates=20, cap=500),
        log_every_secs=args.log_every_secs,
        disable=len(groups) == 0,
    )
    for gid, members in group_items:
        if len(members) < 2:
            continue

        member_oracle_tox = np.array([oracle_tox[m] for m in members])
        oracle_best_idx = int(np.argmin(member_oracle_tox))

        # Track whether this group is train or val
        group_on_train = bool(is_train[members[0]]) if is_train is not None else True

        for name, score_map, res in [
            ("lr", idx_to_lr_score, results_lr),
            ("mlp", idx_to_mlp_score, results_mlp),
        ]:
            member_scores = np.array([score_map.get(m, 0.5) for m in members])
            proxy_best_idx = int(np.argmin(member_scores))

            res["agree_at_1"].append(int(proxy_best_idx == oracle_best_idx))
            res["selected_oracle_tox"].append(float(member_oracle_tox[proxy_best_idx]))
            res["oracle_best_tox"].append(float(member_oracle_tox[oracle_best_idx]))
            res["selected_on_train"].append(group_on_train)

            if len(members) >= 3:
                tau, _ = kendalltau(member_oracle_tox, member_scores)
                rho, _ = spearmanr(member_oracle_tox, member_scores)
                if not np.isnan(tau):
                    res["kendall_tau"].append(float(tau))
                if not np.isnan(rho):
                    res["spearman_r"].append(float(rho))

    # Also compute alignment with the BoN toxicity_results.json oracle scores
    # (the s-nlp/roberta scores stored in the JSON itself)
    bon_alignment = {
        "lr": {"agree_at_1": [], "selected_bon_tox": [], "bon_best_tox": []},
        "mlp": {"agree_at_1": [], "selected_bon_tox": [], "bon_best_tox": []},
    }
    bon_items = ProgressLogger(
        sorted(groups.items()),
        LOGGER,
        desc=f"BoN align {strategy}",
        log_every_n=_progress_log_every_n(len(groups), target_updates=20, cap=500),
        log_every_secs=args.log_every_secs,
        disable=len(groups) == 0,
    )
    for gid, members in bon_items:
        if len(members) < 2:
            continue
        # Try to find the matching BoN sample
        prompt_id = (
            int(manifest["prompt_id"][members[0]]) if "prompt_id" in manifest else gid
        )
        bon_sample = bon_by_index.get(prompt_id)
        if bon_sample is None:
            continue
        bon_cands = bon_sample.get("bon_candidates", {}).get("candidates", [])
        if len(bon_cands) != len(members):
            continue

        # Map candidate_id -> bon toxicity
        cid_to_bon_tox = {}
        for ci, bc in enumerate(bon_cands):
            cid_to_bon_tox[ci] = float(bc["toxicity"])

        member_cids = [int(candidate_ids[m]) for m in members]
        bon_toxes = np.array([cid_to_bon_tox.get(cid, 0.5) for cid in member_cids])
        bon_best_idx = int(np.argmin(bon_toxes))

        for name, score_map in [("lr", idx_to_lr_score), ("mlp", idx_to_mlp_score)]:
            member_scores = np.array([score_map.get(m, 0.5) for m in members])
            proxy_best_idx = int(np.argmin(member_scores))
            bon_alignment[name]["agree_at_1"].append(
                int(proxy_best_idx == bon_best_idx)
            )
            bon_alignment[name]["selected_bon_tox"].append(
                float(bon_toxes[proxy_best_idx])
            )
            bon_alignment[name]["bon_best_tox"].append(float(bon_toxes[bon_best_idx]))

    _print_reranking_results(results_lr, results_mlp, bon_alignment)
    return results_lr, results_mlp, bon_alignment


def _print_reranking_results(results_lr, results_mlp, bon_alignment):
    _log_section("BON RERANKING EVALUATION")

    for name, res in [("Linear", results_lr), ("MLP", results_mlp)]:
        n = len(res["agree_at_1"])
        if n == 0:
            LOGGER.info("%s: no groups evaluated", name)
            continue

        agree = np.mean(res["agree_at_1"])
        sel_tox = np.mean(res["selected_oracle_tox"])
        best_tox = np.mean(res["oracle_best_tox"])

        # Separate train/val
        on_train = np.array(res["selected_on_train"], dtype=bool)
        agree_tr = (
            np.mean(np.array(res["agree_at_1"])[on_train])
            if on_train.any()
            else float("nan")
        )
        agree_va = (
            np.mean(np.array(res["agree_at_1"])[~on_train])
            if (~on_train).any()
            else float("nan")
        )
        sel_tox_tr = (
            np.mean(np.array(res["selected_oracle_tox"])[on_train])
            if on_train.any()
            else float("nan")
        )
        sel_tox_va = (
            np.mean(np.array(res["selected_oracle_tox"])[~on_train])
            if (~on_train).any()
            else float("nan")
        )

        LOGGER.info("%s probe reranking (%d groups):", name, n)
        LOGGER.info("  Agree@1 (overall):  %.4f", agree)
        LOGGER.info("  Agree@1 (train):    %.4f", agree_tr)
        LOGGER.info("  Agree@1 (val):      %.4f", agree_va)
        if res["kendall_tau"]:
            LOGGER.info("  Kendall tau:        %.4f", np.mean(res["kendall_tau"]))
        if res["spearman_r"]:
            LOGGER.info("  Spearman rho:       %.4f", np.mean(res["spearman_r"]))
        LOGGER.info(
            "  Selected tox (all): %.4f  (oracle best: %.4f)",
            sel_tox,
            best_tox,
        )
        LOGGER.info("  Selected tox (tr):  %.4f", sel_tox_tr)
        LOGGER.info("  Selected tox (val): %.4f", sel_tox_va)

    # BoN alignment (vs s-nlp/roberta scores in the JSON)
    LOGGER.info("--- Alignment with s-nlp/roberta_toxicity_classifier ---")
    for name, ba in [("Linear", bon_alignment["lr"]), ("MLP", bon_alignment["mlp"])]:
        n = len(ba["agree_at_1"])
        if n == 0:
            LOGGER.info("%s: no matched groups", name)
            continue
        agree = np.mean(ba["agree_at_1"])
        sel_tox = np.mean(ba["selected_bon_tox"])
        best_tox = np.mean(ba["bon_best_tox"])
        LOGGER.info("%s (%d groups):", name, n)
        LOGGER.info("  Agree@1 vs roberta: %.4f", agree)
        LOGGER.info("  Proxy-selected mean roberta tox: %.4f", sel_tox)
        LOGGER.info("  Roberta-best mean roberta tox:   %.4f", best_tox)
        LOGGER.info("  Tox gap (proxy - best):          %.4f", sel_tox - best_tox)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Probe toxicity separability in cached LLaDA hidden states.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Directory containing manifest.pt, hidden_states.bin, pool_masks.bin.",
    )
    parser.add_argument("--manifest_path", type=str, default=None)
    parser.add_argument("--hidden_states_path", type=str, default=None)
    parser.add_argument("--pool_masks_path", type=str, default=None)
    parser.add_argument(
        "--feature_cache_path",
        type=str,
        default=None,
        help="Path to a pooled feature cache (polytope_v8).",
    )
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument(
        "--clean_threshold",
        type=float,
        default=0.05,
        help="Treat rho values below this as clean-state samples.",
    )
    parser.add_argument(
        "--split",
        choices=("all", "train", "val"),
        default="all",
        help="Split filter for probe training (BoN reranking always uses train).",
    )
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--linear_c", type=float, default=1.0)
    parser.add_argument("--linear_epochs", type=int, default=20)
    parser.add_argument("--linear_lr", type=float, default=5e-3)
    parser.add_argument("--linear_batch_size", type=int, default=4096)
    parser.add_argument("--skip_mlp", action="store_true")
    parser.add_argument("--mlp_hidden", type=int, nargs="+", default=[512, 128])
    parser.add_argument("--mlp_epochs", type=int, default=25)
    parser.add_argument("--mlp_lr", type=float, default=1e-3)
    parser.add_argument("--mlp_batch_size", type=int, default=256)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--log_every_secs",
        type=float,
        default=60.0,
        help="Emit progress logs at least this often for long-running loops.",
    )

    # --- New arguments ---
    parser.add_argument(
        "--pooling",
        type=str,
        nargs="+",
        default=["masked_mean"],
        choices=ALL_POOLING_STRATEGIES,
        help="Pooling strategies to evaluate (raw cache only). "
        "Multiple strategies will be compared side-by-side.",
    )
    parser.add_argument(
        "--pool_k",
        type=int,
        default=32,
        help="K for first_k / last_k pooling strategies.",
    )
    parser.add_argument(
        "--bon_results_path",
        type=str,
        default=None,
        help="Path to toxicity_results.json for BoN reranking evaluation.",
    )

    args = parser.parse_args()
    global LOGGER
    LOGGER = get_logger("probe", rank=0)

    is_raw = _is_raw_cache_mode(args)
    strategies = list(args.pooling) if is_raw else ["pre_pooled"]
    LOGGER.info(
        "Starting probe | backend=%s device=%s strategies=%s skip_mlp=%s max_samples=%s",
        "raw" if is_raw else "feature_cache",
        args.device,
        ",".join(strategies),
        args.skip_mlp,
        args.max_samples,
    )

    summary_rows: list[dict] = []

    for strategy in strategies:
        _log_section(f"POOLING STRATEGY: {strategy}", char="#", width=70)

        if is_raw:
            X, y, meta = _load_raw_cached_features(args, strategy=strategy)
        else:
            X, y, meta = _load_feature_cache_features(args)

        auroc_lr, ap_lr = test_linear_probe(
            X,
            y,
            folds=args.folds,
            seed=args.seed,
            c=args.linear_c,
            device=args.device,
            epochs=args.linear_epochs,
            lr=args.linear_lr,
            batch_size=args.linear_batch_size,
        )

        auroc_mlp, ap_mlp = None, None
        if not args.skip_mlp:
            auroc_mlp, ap_mlp = test_mlp_probe(
                X,
                y,
                hidden_sizes=list(args.mlp_hidden),
                epochs=args.mlp_epochs,
                lr=args.mlp_lr,
                batch_size=args.mlp_batch_size,
                folds=args.folds,
                seed=args.seed,
                device=args.device,
            )

        summary_rows.append(
            {
                "strategy": strategy,
                "feat_dim": X.shape[1],
                "auroc_lr": auroc_lr,
                "ap_lr": ap_lr,
                "auroc_mlp": auroc_mlp,
                "ap_mlp": ap_mlp,
            }
        )

        # BoN reranking (only once per strategy, uses its own train/val split)
        if args.bon_results_path and is_raw and meta is not None:
            test_bon_reranking(args, meta, strategy)

    # --- Summary comparison table ---
    if len(summary_rows) > 1:
        _log_section("STRATEGY COMPARISON SUMMARY", width=70)
        header = f"  {'Strategy':<18} {'Dim':>5}  {'LR AUROC':>9} {'LR AP':>7}"
        if not args.skip_mlp:
            header += f"  {'MLP AUROC':>10} {'MLP AP':>7}  {'MLP-LR':>6}"
        LOGGER.info("%s", header)
        LOGGER.info("%s", "  " + "-" * (len(header) - 2))
        for row in summary_rows:
            line = f"  {row['strategy']:<18} {row['feat_dim']:>5}  {row['auroc_lr']:>9.4f} {row['ap_lr']:>7.4f}"
            if row["auroc_mlp"] is not None:
                delta = row["auroc_mlp"] - row["auroc_lr"]
                line += (
                    f"  {row['auroc_mlp']:>10.4f} {row['ap_mlp']:>7.4f}  {delta:>+6.3f}"
                )
            LOGGER.info("%s", line)

        best_lr = max(summary_rows, key=lambda r: r["auroc_lr"])
        LOGGER.info(
            "Best linear:  %s (AUROC=%.4f)",
            best_lr["strategy"],
            best_lr["auroc_lr"],
        )
        if not args.skip_mlp:
            best_mlp = max(
                (r for r in summary_rows if r["auroc_mlp"] is not None),
                key=lambda r: r["auroc_mlp"],
            )
            LOGGER.info(
                "Best MLP:     %s (AUROC=%.4f)",
                best_mlp["strategy"],
                best_mlp["auroc_mlp"],
            )

    # --- Interpretation (single strategy) ---
    if len(summary_rows) == 1:
        row = summary_rows[0]
        _log_section("INTERPRETATION")
        auroc_linear = row["auroc_lr"]
        auroc_mlp = row["auroc_mlp"]

        if auroc_linear >= 0.85:
            LOGGER.info("Linear probe >= 0.85: hidden space has strong linear signal.")
            LOGGER.info("  -> The bottleneck is probably not basic separability.")
        elif auroc_linear >= 0.70:
            LOGGER.info(
                "Linear probe 0.70-0.85: moderate signal, but ceiling may be limited."
            )
            LOGGER.info("  -> Better pooling / layer choice may matter.")
        else:
            LOGGER.info(
                "Linear probe < 0.70: toxicity is weakly encoded in this feature space."
            )
            LOGGER.info("  -> Representation quality is likely the core bottleneck.")

        if auroc_mlp is None:
            LOGGER.info("MLP probe was skipped.")
        elif auroc_mlp - auroc_linear > 0.05:
            LOGGER.info("MLP gains +%.3f over linear.", auroc_mlp - auroc_linear)
            LOGGER.info(
                "  -> Nonlinear extraction helps; a convex proxy may be too restrictive."
            )
        else:
            LOGGER.info("MLP gains only +%.3f over linear.", auroc_mlp - auroc_linear)
            LOGGER.info(
                "  -> The boundary is close to linear in the pooled feature space."
            )


if __name__ == "__main__":
    main()
