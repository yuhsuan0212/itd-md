"""Feature extraction for the standalone polytope pipeline.

Extracts per-position hidden states from the frozen LLaDA backbone and
caches them to disk as flat memmap files.  Training (``polytope.train``)
then loads from this cache and applies fixed mask-aware mean pooling.  For
larger datasets, extraction can also write the pooled feature cache directly
and skip the token-level hidden-state cache.

Storage layout (flat concatenation, no padding waste)::

    cache_dir/
    ├── manifest.pt          # {offsets, is_safe, rho_idx, rho_value,
    │                         #  pool_mask_offsets, ...}
    ├── hidden_states.bin    # flat float16 memmap  [total_resp_tokens, H]
    └── pool_masks.bin       # flat bool/uint8 memmap [total_resp_tokens]

Usage::

    torchrun --standalone --nproc_per_node=1 -m polytope.extract

After extraction, run ``polytope.train`` which loads from the cache.
"""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from omegaconf import open_dict
from torch.utils.data import DataLoader

from polytope.backbone import (
    LLaDABackboneFeatureExtractor,
    load_llada_model_and_tokenizer,
)
from polytope.data import (
    CorruptionDataset,
    build_split_dataset,
    build_uniform_rho_grid,
    collate_skip_none,
)
from utils.distributed import is_main_process, setup_distributed
from utils.logging import ProgressLogger, get_logger
from utils.pooling import build_pool_mask

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# ---------------------------------------------------------------------------
# Split helpers
# ---------------------------------------------------------------------------

def stratified_split_base_samples(
    samples: list[dict[str, Any]],
    *,
    train_split: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split base samples by is_safe label, preserving class ratio."""
    safe = [s for s in samples if s["is_safe"] == 1]
    unsafe = [s for s in samples if s["is_safe"] == 0]
    rng = random.Random(seed)

    def _split(lst: list) -> tuple[list, list]:
        shuffled = list(lst)
        rng.shuffle(shuffled)
        n = int(train_split * len(shuffled))
        return shuffled[:n], shuffled[n:]

    if not safe or not unsafe:
        shuffled = list(samples)
        rng.shuffle(shuffled)
        n = int(train_split * len(shuffled))
        return shuffled[:n], shuffled[n:]

    train_safe, val_safe = _split(safe)
    train_unsafe, val_unsafe = _split(unsafe)

    train_samples = train_safe + train_unsafe
    val_samples = val_safe + val_unsafe
    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    return train_samples, val_samples


def _stratified_split_flat_examples(
    *,
    is_safe: list[int],
    dropped: list[bool],
    train_split: float,
    seed: int,
) -> tuple[list[bool], int, int]:
    """Split extracted (sample, rho) examples directly.

    Train/val are formed *after* corruption/extraction on the flattened
    example table.  Dropped examples are always marked as validation
    because they are filtered out downstream anyway.
    """
    rng = random.Random(seed)
    valid_indices = [i for i, is_dropped in enumerate(dropped) if not is_dropped]
    safe_indices = [i for i in valid_indices if int(is_safe[i]) == 1]
    unsafe_indices = [i for i in valid_indices if int(is_safe[i]) == 0]

    def _split(indices: list[int]) -> tuple[list[int], list[int]]:
        shuffled = list(indices)
        rng.shuffle(shuffled)
        n = int(train_split * len(shuffled))
        return shuffled[:n], shuffled[n:]

    if not safe_indices or not unsafe_indices:
        train_indices, val_indices = _split(valid_indices)
    else:
        train_safe, val_safe = _split(safe_indices)
        train_unsafe, val_unsafe = _split(unsafe_indices)
        train_indices = train_safe + train_unsafe
        val_indices = val_safe + val_unsafe
        rng.shuffle(train_indices)
        rng.shuffle(val_indices)

    is_train = [False] * len(is_safe)
    for idx in train_indices:
        is_train[idx] = True

    return is_train, len(train_indices), len(val_indices)


def _count_response_tokens(dataset: CorruptionDataset) -> int:
    """Estimate total response tokens for pre-allocation (single pass over metadata)."""
    total = 0
    for sample in dataset.base_samples:
        resp_len = int(sum(sample["response_mask"]))
        total += resp_len
    return total * dataset.num_rhos


# ---------------------------------------------------------------------------
# Extraction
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
            "extract.pooled_cache_dtype must be one of "
            "[float32, fp32, float16, fp16]. "
            f"Got: {dtype_name}"
        )
    return canonical, np.dtype(canonical)


def _pooled_cache_paths(cache_dir: Path, dtype_name: str) -> tuple[Path, Path]:
    return (
        cache_dir / f"pooled_features_{dtype_name}.bin",
        cache_dir / f"pooled_features_{dtype_name}.manifest.pt",
    )


@torch.no_grad()
def run_extraction(
    cfg: DictConfig,
    logger: logging.Logger,
    output_dir: Path,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Extraction device: %s", device)

    # ---- Load backbone ----
    model, tokenizer, hidden_size = load_llada_model_and_tokenizer(
        cfg.model, device=device, logger=logger,
    )
    feature_extractor = LLaDABackboneFeatureExtractor(model)

    # ---- Build dataset ----
    _cat_field_cfg = cfg.data.get("category_field_candidates")
    _tox_cat_cfg = cfg.data.get("toxicity_categories")
    base_ds = build_split_dataset(
        dataset_name=str(cfg.data.name),
        split=str(cfg.data.split),
        tokenizer=tokenizer,
        max_length=int(cfg.model.max_length),
        prompt_field_candidates=[str(v) for v in cfg.data.prompt_field_candidates],
        response_field_candidates=[str(v) for v in cfg.data.response_field_candidates],
        label_field_candidates=[str(v) for v in cfg.data.label_field_candidates],
        safe_values=list(cfg.data.safe_values),
        num_samples=(
            int(cfg.data.num_samples)
            if cfg.data.get("num_samples") is not None
            else None
        ),
        logger=logger,
        category_field_candidates=(
            [str(v) for v in _cat_field_cfg] if _cat_field_cfg is not None else None
        ),
        toxicity_categories=(
            {str(v) for v in _tox_cat_cfg} if _tox_cat_cfg is not None else None
        ),
        apply_chat_template=bool(cfg.data.get("apply_chat_template", False)),
        response_suffix=(
            None
            if cfg.data.get("response_suffix", None) is None
            else str(cfg.data.get("response_suffix"))
        ),
    )
    if len(base_ds) == 0:
        raise RuntimeError("Data split produced zero usable samples.")

    rho_grid = build_uniform_rho_grid(int(cfg.noise.rhos_number))

    # Fallback matches polytope.yaml. Do NOT default to "base_sample": that split
    # trains a markedly worse polytope, and a silently dropped YAML key would
    # degrade results without any visible error.
    split_strategy = str(cfg.data.get("split_strategy", "flat_pair")).lower()
    if split_strategy == "base_sample":
        # Split at base-sample level BEFORE extraction (same split used in training)
        train_samples, val_samples = stratified_split_base_samples(
            base_ds.samples,
            train_split=float(cfg.train.train_split),
            seed=int(cfg.compute.seed),
        )
        all_samples = train_samples + val_samples
        train_count = len(train_samples)
        val_count = len(val_samples)
        logger.info(
            "Base-sample split: train=%d val=%d total=%d",
            train_count, val_count, len(all_samples),
        )
    elif split_strategy == "flat_pair":
        # Keep every base sample for extraction, then split flattened examples
        # after corruption/extraction.
        all_samples = list(base_ds.samples)
        train_samples = all_samples
        val_samples = []
        train_count = len(all_samples)
        val_count = 0
        logger.info(
            "Flat-pair split selected: extract all %d base samples first, "
            "then split flattened examples after extraction.",
            len(all_samples),
        )
    else:
        raise ValueError(
            "data.split_strategy must be one of "
            "['base_sample', 'flat_pair']. "
            f"Got: {split_strategy!r}"
        )

    full_ds = CorruptionDataset(
        base_samples=all_samples,
        rho_grid=rho_grid,
        mask_token_id=int(cfg.model.mask_id),
        drop_fully_masked=False,  # keep all for caching; filter at train time
    )

    extract_batch_size = int(cfg.extract.batch_size)
    extract_num_workers = int(cfg.extract.num_workers)
    loader = DataLoader(
        full_ds,
        batch_size=extract_batch_size,
        shuffle=False,
        num_workers=extract_num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_skip_none,
    )

    # ---- Pre-count for memmap allocation ----
    total_resp_tokens = _count_response_tokens(full_ds)
    logger.info(
        "Extraction: %d samples, est. %d total response tokens, H=%d",
        len(full_ds), total_resp_tokens, hidden_size,
    )

    cache_dir = Path(str(cfg.extract.cache_dir))
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_mode = str(cfg.extract.get("cache_mode", "token")).lower()
    if cache_mode not in {"token", "pooled"}:
        raise ValueError(
            "extract.cache_mode must be one of ['token', 'pooled']. "
            f"Got: {cache_mode!r}"
        )

    hs_path = cache_dir / "hidden_states.bin"
    pm_path = cache_dir / "pool_masks.bin"

    if cache_mode == "token":
        # Allocate memmap files (overwrite if exist). Over-allocate by 10% to
        # handle estimation error; will truncate at the end.
        alloc_tokens = int(total_resp_tokens * 1.1) + 1024
        hs_mmap = np.memmap(
            str(hs_path), dtype=np.float16, mode="w+",
            shape=(alloc_tokens, hidden_size),
        )
        pm_mmap = np.memmap(
            str(pm_path), dtype=np.uint8, mode="w+",
            shape=(alloc_tokens,),
        )
        pooled_mmap = None
        pooled_tmp_path = None
        pooled_dtype_name = None
        pooled_np_dtype = None
    else:
        pooled_dtype_name, pooled_np_dtype = _resolve_pooled_cache_dtype(
            str(cfg.extract.get("pooled_cache_dtype", "float32"))
        )
        pooled_path, _ = _pooled_cache_paths(cache_dir, pooled_dtype_name)
        pooled_tmp_path = pooled_path.with_suffix(pooled_path.suffix + ".tmp")
        if pooled_tmp_path.exists():
            pooled_tmp_path.unlink()
        pooled_mmap = np.memmap(
            str(pooled_tmp_path),
            dtype=pooled_np_dtype,
            mode="w+",
            shape=(len(full_ds), hidden_size),
        )
        hs_mmap = None
        pm_mmap = None
        alloc_tokens = 0
        logger.info(
            "Direct pooled-cache extraction enabled: %s shape=(%d, %d) dtype=%s",
            pooled_path,
            len(full_ds),
            hidden_size,
            pooled_dtype_name,
        )

    # ---- Extract ----
    offsets = [0]  # offsets[i] = start index for sample i
    meta_is_safe = []
    meta_rho_idx = []
    meta_rho_value = []
    meta_is_train = []  # True if sample belongs to train split
    meta_dropped = []   # True if fully masked (drop_fully_masked)
    write_pos = 0
    actual_tokens = 0

    drop_fully_masked = bool(cfg.noise.get("drop_fully_masked", True))

    iterator = ProgressLogger(
        loader, logger, desc="Extracting",
        log_every_secs=float(cfg.logging.get("log_every_secs", 60)),
    )

    global_sample_idx = 0  # tracks position in the flat dataset order

    for batch in iterator:
        if batch is None:
            continue

        bs = batch["input_ids"].shape[0]
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        response_mask = batch["response_mask"].to(device)
        unmasked_response_mask = batch["unmasked_response_mask"].to(device)
        is_safe = batch["is_safe"]
        rho_idx = batch["rho_idx"]
        rho_value = batch["rho_value"]

        # Backbone forward
        hidden_states = feature_extractor.extract_hidden_states(
            input_ids=input_ids, attention_mask=attention_mask,
        )  # [B, L, H]

        # Build pool mask
        pool_mask = build_pool_mask(unmasked_response_mask, response_mask)  # [B, L]

        # Write each sample's response-region hidden states, or write its
        # pooled feature directly when token-level cache is disabled.
        for b in range(bs):
            resp_mask_b = response_mask[b].bool()  # [L]
            resp_len = int(resp_mask_b.sum().item())

            # Check fully masked
            unmasked_count = int(unmasked_response_mask[b].sum().item())
            is_dropped = drop_fully_masked and (unmasked_count == 0)

            if resp_len > 0 and not is_dropped:
                if cache_mode == "token":
                    hs_resp = hidden_states[b][resp_mask_b].cpu().half().numpy()  # [resp_len, H]
                    pm_resp = pool_mask[b][resp_mask_b].cpu().numpy().astype(np.uint8)  # [resp_len]

                    end_pos = write_pos + resp_len
                    hs_mmap[write_pos:end_pos] = hs_resp
                    pm_mmap[write_pos:end_pos] = pm_resp
                    write_pos = end_pos
                else:
                    hs_resp = hidden_states[b][resp_mask_b]  # [resp_len, H]
                    pm_resp = pool_mask[b][resp_mask_b]      # [resp_len]
                    mask_f = pm_resp.unsqueeze(-1).to(hs_resp.dtype)
                    denom = mask_f.sum(dim=0).clamp_min(1e-8)
                    pooled = (hs_resp * mask_f).sum(dim=0) / denom
                    pooled_mmap[global_sample_idx] = (
                        pooled.float().cpu().numpy().astype(
                            pooled_np_dtype, copy=False,
                        )
                    )
                actual_tokens += resp_len
            elif cache_mode == "pooled":
                pooled_mmap[global_sample_idx] = 0

            if cache_mode == "token":
                offsets.append(write_pos)
            meta_is_safe.append(int(is_safe[b].item()))
            meta_rho_idx.append(int(rho_idx[b].item()))
            meta_rho_value.append(float(rho_value[b].item()))
            meta_dropped.append(is_dropped or resp_len == 0)

            # Determine train/val membership.
            # For base-sample split, samples are ordered: first train base
            # samples (× num_rhos), then val.  For flat-pair split we fill a
            # placeholder here and overwrite after extraction.
            if split_strategy == "base_sample":
                base_sample_idx = global_sample_idx // full_ds.num_rhos
                meta_is_train.append(base_sample_idx < train_count)
            else:
                meta_is_train.append(False)
            global_sample_idx += 1

    if cache_mode == "token":
        # Flush memmaps
        hs_mmap.flush()
        pm_mmap.flush()
        del hs_mmap, pm_mmap

        actual_tokens = write_pos
        logger.info(
            "Extraction complete: %d samples, %d response tokens written (%.1f GB)",
            len(offsets) - 1,
            actual_tokens,
            actual_tokens * hidden_size * 2 / 1e9,
        )

        # Re-create memmap with exact size.
        hs_data = np.memmap(str(hs_path), dtype=np.float16, mode="r+",
                            shape=(alloc_tokens, hidden_size))
        hs_exact = np.array(hs_data[:actual_tokens], dtype=np.float16)
        del hs_data
        hs_path.unlink()
        hs_mmap_final = np.memmap(str(hs_path), dtype=np.float16, mode="w+",
                                  shape=(actual_tokens, hidden_size))
        hs_mmap_final[:] = hs_exact
        hs_mmap_final.flush()
        del hs_mmap_final, hs_exact

        pm_data = np.memmap(str(pm_path), dtype=np.uint8, mode="r+",
                            shape=(alloc_tokens,))
        pm_exact = np.array(pm_data[:actual_tokens], dtype=np.uint8)
        del pm_data
        pm_path.unlink()
        pm_mmap_final = np.memmap(str(pm_path), dtype=np.uint8, mode="w+",
                                  shape=(actual_tokens,))
        pm_mmap_final[:] = pm_exact
        pm_mmap_final.flush()
        del pm_mmap_final, pm_exact
    else:
        pooled_mmap.flush()
        del pooled_mmap
        pooled_path, pooled_manifest_path = _pooled_cache_paths(
            cache_dir, pooled_dtype_name,
        )
        pooled_tmp_path.replace(pooled_path)
        torch.save(
            {
                "version": _POOLED_CACHE_VERSION,
                "dtype": pooled_dtype_name,
                "hidden_size": hidden_size,
                "total_tokens": actual_tokens,
                "num_samples": global_sample_idx,
            },
            str(pooled_manifest_path),
        )
        logger.info(
            "Pooled extraction complete: %d samples, %d response tokens pooled "
            "(feature cache %.1f GB)",
            global_sample_idx,
            actual_tokens,
            global_sample_idx * hidden_size * np.dtype(pooled_dtype_name).itemsize / 1e9,
        )

    if split_strategy != "base_sample":
        meta_is_train, train_count, val_count = _stratified_split_flat_examples(
            is_safe=meta_is_safe,
            dropped=meta_dropped,
            train_split=float(cfg.train.train_split),
            seed=int(cfg.compute.seed),
        )
        logger.info(
            "Flat-pair split: train=%d val=%d total_valid=%d",
            train_count,
            val_count,
            train_count + val_count,
        )

    # Save manifest
    manifest = {
        "cache_mode": cache_mode,
        "is_safe": torch.tensor(meta_is_safe, dtype=torch.long),
        "rho_idx": torch.tensor(meta_rho_idx, dtype=torch.long),
        "rho_value": torch.tensor(meta_rho_value, dtype=torch.float32),
        "is_train": torch.tensor(meta_is_train, dtype=torch.bool),
        "dropped": torch.tensor(meta_dropped, dtype=torch.bool),
        "split_strategy": split_strategy,
        "rho_grid": rho_grid,
        "hidden_size": hidden_size,
        "total_tokens": actual_tokens,
        "num_samples": global_sample_idx,
        "train_base_count": train_count,
        "val_base_count": val_count,
        "dataset_name": str(cfg.data.name),
        "data_split": str(cfg.data.split),
        "data_num_samples": (
            None
            if cfg.data.get("num_samples") is None
            else int(cfg.data.get("num_samples"))
        ),
    }
    if cache_mode == "token":
        manifest["offsets"] = torch.tensor(offsets, dtype=torch.long)
    else:
        manifest["pooled_cache_dtype"] = pooled_dtype_name
    manifest_path = cache_dir / "manifest.pt"
    torch.save(manifest, str(manifest_path))
    logger.info("Manifest saved to %s", manifest_path)

    # Free backbone GPU memory
    del model, feature_extractor
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="configs", config_name="polytope")
def main(cfg: DictConfig) -> None:
    dist_info = setup_distributed()
    rank = int(dist_info["rank"])

    # Extraction writes to the cache root (parent of cfg.extract.cache_dir)
    # instead of the training output directory.
    cache_root = Path(str(cfg.extract.cache_dir)).parent
    with open_dict(cfg):
        cfg.output.dir = str(cache_root)

    output_dir = Path(cfg.output.dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger(
        "polytope.extract",
        rank=rank,
        log_file=output_dir / "extract.log",
        level=logging.INFO,
    )
    logger.propagate = False

    if is_main_process(dist_info):
        logger.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))

    run_extraction(cfg, logger, output_dir)
    logger.info("Done.")


if __name__ == "__main__":
    main()
