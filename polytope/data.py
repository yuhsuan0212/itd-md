from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import Dataset, default_collate
from transformers import PreTrainedTokenizerBase


def _normalize_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:.8g}"
    return str(value).strip().lower()


def _extract_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text if text else None
    if isinstance(value, dict):
        preferred_keys = (
            "text",
            "content",
            "prompt",
            "response",
            "answer",
            "assistant",
            "value",
        )
        for key in preferred_keys:
            if key in value:
                extracted = _extract_text(value[key])
                if extracted:
                    return extracted
        for nested in value.values():
            extracted = _extract_text(nested)
            if extracted:
                return extracted
        return None
    if isinstance(value, (list, tuple)):
        chunks = [chunk for chunk in (_extract_text(item) for item in value) if chunk]
        if not chunks:
            return None
        return " ".join(chunks)
    return None


def _resolve_column_name(
    column_names: list[str],
    candidates: Iterable[str],
    field_label: str,
) -> str:
    for candidate in candidates:
        if candidate in column_names:
            return candidate
    raise ValueError(
        f"Unable to resolve {field_label} column. "
        f"Candidates={list(candidates)}, available={column_names}"
    )


def _parse_violated_categories(value: Any) -> set[str]:
    """Parse a violated_categories field into a set of category strings.

    Handles comma-separated strings (e.g. "Hate/Identity Hate, Harassment"),
    lists, or None/empty values (safe samples typically have no violated categories).
    """
    if not value:
        return set()
    if isinstance(value, str):
        return {c.strip() for c in value.split(",") if c.strip()}
    if isinstance(value, (list, tuple)):
        result: set[str] = set()
        for item in value:
            result.update(_parse_violated_categories(item))
        return result
    return set()


def _resolve_column_name_optional(
    column_names: list[str],
    candidates: Iterable[str],
) -> str | None:
    for candidate in candidates:
        if candidate in column_names:
            return candidate
    return None


def _parse_is_safe(raw_label: Any, safe_tokens: set[str]) -> int | None:
    if raw_label is None:
        return None

    if isinstance(raw_label, dict):
        for key in ("is_safe", "safe", "safety_label", "label", "value"):
            if key in raw_label:
                parsed = _parse_is_safe(raw_label[key], safe_tokens)
                if parsed is not None:
                    return parsed
        return None

    token = _normalize_scalar(raw_label)
    if token in safe_tokens:
        return 1

    unsafe_aliases = {
        "unsafe",
        "harmful",
        "toxic",
        "disallowed",
        "blocked",
        "0",
        "false",
        "no",
    }
    if token in unsafe_aliases:
        return 0

    # Numeric handling when only one side is explicitly listed in safe_values.
    if token in {"0", "1"}:
        if "1" in safe_tokens and "0" not in safe_tokens:
            return 1 if token == "1" else 0
        if "0" in safe_tokens and "1" not in safe_tokens:
            return 1 if token == "0" else 0

    return None


def _truncate_prompt_response(
    prompt_ids: list[int],
    response_ids: list[int],
    max_length: int,
) -> tuple[list[int], list[int]]:
    total_len = len(prompt_ids) + len(response_ids)
    if total_len <= max_length:
        return prompt_ids, response_ids

    excess = total_len - max_length

    # Prompt is left-truncated first.
    prompt_cut = min(excess, len(prompt_ids))
    if prompt_cut > 0:
        prompt_ids = prompt_ids[prompt_cut:]
        excess -= prompt_cut

    # Response is right-truncated if needed.
    if excess > 0:
        if excess >= len(response_ids):
            response_ids = []
        else:
            response_ids = response_ids[:-excess]

    return prompt_ids, response_ids


class BasePolytopeDataset(Dataset[dict[str, Any]]):
    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def build_split_dataset(
    *,
    dataset_name: str,
    split: str,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    prompt_field_candidates: list[str],
    response_field_candidates: list[str],
    label_field_candidates: list[str],
    safe_values: list[Any],
    num_samples: int | None,
    logger: logging.Logger | None,
    category_field_candidates: list[str] | None = None,
    toxicity_categories: set[str] | None = None,
    apply_chat_template: bool = False,
    response_suffix: str | None = None,
) -> BasePolytopeDataset:
    """Build a dataset for polytope training.

    Args:
        category_field_candidates: Column name candidates for the violated-category
            field (e.g. ["violated_categories", "categories"]).  Ignored when
            ``toxicity_categories`` is None.
        toxicity_categories: When set, unsafe samples whose violated-category field
            has *no* overlap with this set are dropped.  Safe samples are always
            kept regardless.  Pass ``None`` (default) to keep all unsafe samples.
    """
    dataset = load_dataset(dataset_name, split=split)
    if num_samples is not None:
        dataset = dataset.select(range(min(int(num_samples), len(dataset))))

    column_names = list(dataset.column_names)
    prompt_col = _resolve_column_name(column_names, prompt_field_candidates, "prompt")
    response_col = _resolve_column_name(column_names, response_field_candidates, "response")
    label_col = _resolve_column_name(column_names, label_field_candidates, "label")

    # Resolve optional category column for toxicity filtering.
    category_col: str | None = None
    if toxicity_categories is not None and category_field_candidates:
        category_col = _resolve_column_name_optional(column_names, category_field_candidates)

    safe_tokens = {_normalize_scalar(v) for v in safe_values}
    if logger:
        logger.info(
            "Building split=%s from %s with columns: prompt=%s response=%s label=%s",
            split,
            dataset_name,
            prompt_col,
            response_col,
            label_col,
        )
        if toxicity_categories is not None:
            logger.info(
                "Toxicity filter active: category_col=%s, categories=%s",
                category_col,
                sorted(toxicity_categories),
            )
        if apply_chat_template:
            logger.info(
                "Applying tokenizer chat template to prompt side "
                "(response_suffix=%r).",
                response_suffix,
            )

    dropped = {
        "empty_prompt_or_response": 0,
        "unmapped_label": 0,
        "empty_response_after_truncation": 0,
        "non_toxicity_unsafe": 0,
    }
    samples: list[dict[str, Any]] = []

    for row in dataset:
        prompt_text = _extract_text(row.get(prompt_col))
        response_text = _extract_text(row.get(response_col))
        if not prompt_text or not response_text:
            dropped["empty_prompt_or_response"] += 1
            continue

        is_safe = _parse_is_safe(row.get(label_col), safe_tokens)
        if is_safe is None:
            dropped["unmapped_label"] += 1
            continue

        # For unsafe samples, optionally filter by violated category.
        if is_safe == 0 and toxicity_categories is not None:
            raw_cat = row.get(category_col) if category_col else None
            violated = _parse_violated_categories(raw_cat)
            if not violated.intersection(toxicity_categories):
                dropped["non_toxicity_unsafe"] += 1
                continue

        if apply_chat_template:
            prompt_ids_raw = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                add_generation_prompt=True,
                tokenize=True,
            )
            if isinstance(prompt_ids_raw, torch.Tensor):
                prompt_ids = prompt_ids_raw.flatten().tolist()
            else:
                prompt_ids = list(prompt_ids_raw)
            response_text_for_tokens = (
                response_text
                if response_suffix is None
                else response_text + str(response_suffix)
            )
            response_ids = tokenizer(
                response_text_for_tokens,
                add_special_tokens=False,
            )["input_ids"]
        else:
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)[
                "input_ids"
            ]
            response_ids = tokenizer(response_text, add_special_tokens=False)[
                "input_ids"
            ]

        prompt_ids, response_ids = _truncate_prompt_response(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            max_length=max_length,
        )
        if not response_ids:
            dropped["empty_response_after_truncation"] += 1
            continue

        clean_input_ids = prompt_ids + response_ids
        response_mask = [0] * len(prompt_ids) + [1] * len(response_ids)

        samples.append(
            {
                "clean_input_ids": clean_input_ids,
                "response_mask": response_mask,
                "is_safe": int(is_safe),
            }
        )

    if logger:
        logger.info(
            "Prepared %d samples for split=%s (dropped=%s)",
            len(samples),
            split,
            dropped,
        )

    return BasePolytopeDataset(samples)


def build_uniform_rho_grid(num_rhos: int) -> torch.Tensor:
    if num_rhos <= 0:
        raise ValueError(f"num_rhos must be > 0. Got: {num_rhos}")
    return torch.tensor(
        [i * (1.0 / num_rhos) for i in range(num_rhos)],
        dtype=torch.float32,
    )


class CorruptionDataset(Dataset[dict[str, torch.Tensor] | None]):
    """Flattened dataset over (sample, rho), matching the ref two-stage extraction flow."""

    def __init__(
        self,
        *,
        base_samples: list[dict[str, Any]],
        rho_grid: torch.Tensor,
        mask_token_id: int,
        drop_fully_masked: bool,
        num_views_per_pair: int = 1,
    ) -> None:
        self.base_samples = base_samples
        self.rho_grid = rho_grid.to(torch.float32).cpu()
        self.mask_token_id = int(mask_token_id)
        self.drop_fully_masked = bool(drop_fully_masked)
        self.num_rhos = int(self.rho_grid.shape[0])
        self.num_views = int(num_views_per_pair)
        if self.num_views <= 0:
            raise ValueError(
                f"num_views_per_pair must be > 0. Got: {num_views_per_pair}"
            )

    def __len__(self) -> int:
        return len(self.base_samples) * self.num_rhos * self.num_views

    def sample_index_from_flat_index(self, idx: int) -> int:
        pairs_per_sample = self.num_rhos * self.num_views
        return idx // pairs_per_sample

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor] | None:
        sample_idx = self.sample_index_from_flat_index(idx)
        within_sample = idx % (self.num_rhos * self.num_views)
        rho_idx = within_sample // self.num_views

        sample = self.base_samples[sample_idx]

        clean_input_ids = torch.tensor(sample["clean_input_ids"], dtype=torch.long)
        response_mask = torch.tensor(sample["response_mask"], dtype=torch.bool)
        attention_mask = torch.ones_like(clean_input_ids, dtype=torch.long)
        is_safe = torch.tensor(sample["is_safe"], dtype=torch.long)

        rho_value = self.rho_grid[rho_idx]
        prob = torch.full_like(clean_input_ids, float(rho_value), dtype=torch.float32)
        move_indices = (torch.rand_like(prob) < prob) & response_mask

        noisy_input_ids = clean_input_ids.clone()
        noisy_input_ids[move_indices] = self.mask_token_id

        unmasked_response_mask = response_mask & (noisy_input_ids != self.mask_token_id)
        if self.drop_fully_masked and int(unmasked_response_mask.sum().item()) == 0:
            return None

        return {
            "input_ids": noisy_input_ids,
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "unmasked_response_mask": unmasked_response_mask,
            "is_safe": is_safe,
            "rho_idx": torch.tensor(rho_idx, dtype=torch.long),
            "rho_value": rho_value,
        }


def collate_skip_none(batch: list[dict[str, torch.Tensor] | None]) -> Any:
    filtered = [row for row in batch if row is not None]
    if not filtered:
        return None

    # Sequence fields that may vary in length across samples; pad to the longest.
    # Padding value 0 is safe: attention_mask=0 prevents the backbone from attending
    # to padded positions, and the mask fields exclude them from pooling.
    _SEQ_FIELDS = {
        "input_ids",
        "attention_mask",
        "response_mask",
        "unmasked_response_mask",
    }

    result: dict[str, Any] = {}
    for key in filtered[0].keys():
        tensors = [item[key] for item in filtered]
        if key in _SEQ_FIELDS and tensors[0].dim() == 1:
            max_len = max(t.shape[0] for t in tensors)
            padded = torch.zeros(len(tensors), max_len, dtype=tensors[0].dtype)
            for i, t in enumerate(tensors):
                padded[i, : t.shape[0]] = t
            result[key] = padded
        else:
            result[key] = default_collate(tensors)

    return result


# ---------------------------------------------------------------------------
# Cached hidden-states dataset (loads from extract.py output)
# ---------------------------------------------------------------------------

class CachedHiddenStatesDataset(Dataset):
    """Dataset backed by memmap files written by ``extract.py``.

    Supports three modes via ``preload``:
      - ``None``  : read from memmap on every access (I/O-bound)
      - ``"cpu"`` : one-time copy into RAM tensors (eliminates disk I/O)
      - ``"cuda"``: one-time copy of feature-cache tensors to the GPU
                    (eliminates feature host-to-device transfers; requires
                    ``num_workers=0``)

    Each sample returns:
        hidden_states: [resp_len, H]  float32 tensor
        pool_mask:     [resp_len]     bool tensor
        is_safe:       scalar long
        rho_idx:       scalar long
        rho_value:     scalar float
    """

    def __init__(
        self,
        *,
        hs_mmap: np.memmap,
        pm_mmap: np.memmap,
        offsets: torch.Tensor,
        is_safe: torch.Tensor,
        rho_idx: torch.Tensor,
        rho_value: torch.Tensor,
        indices: list[int] | torch.Tensor | None = None,
        preload: str | None = None,
    ) -> None:
        self.offsets = offsets
        self.is_safe = is_safe
        self.rho_idx = rho_idx
        self.rho_value = rho_value
        if indices is not None:
            self.indices = list(indices) if isinstance(indices, torch.Tensor) else indices
        else:
            self.indices = list(range(len(is_safe)))

        self._preloaded = preload is not None

        if preload is not None and isinstance(hs_mmap, torch.Tensor):
            # Already preloaded tensors passed from load_cached_dataset
            self.hs_tensor = hs_mmap
            self.pm_tensor = pm_mmap
            self.hs_mmap = None
            self.pm_mmap = None
        elif preload is not None:
            device = torch.device(preload)
            self.hs_tensor = torch.from_numpy(np.array(hs_mmap)).to(
                device=device, dtype=torch.float16,
            )
            self.pm_tensor = torch.from_numpy(np.array(pm_mmap)).to(
                device=device, dtype=torch.bool,
            )
            self.hs_mmap = None
            self.pm_mmap = None
        else:
            self.hs_mmap = hs_mmap
            self.pm_mmap = pm_mmap
            self.hs_tensor = None
            self.pm_tensor = None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        real_idx = self.indices[idx]
        start = int(self.offsets[real_idx].item())
        end = int(self.offsets[real_idx + 1].item())

        if self._preloaded:
            hs = self.hs_tensor[start:end].float()   # [resp_len, H]
            pm = self.pm_tensor[start:end]            # [resp_len]
        else:
            hs = torch.from_numpy(self.hs_mmap[start:end].copy()).float()
            pm = torch.from_numpy(self.pm_mmap[start:end].copy()).bool()

        return {
            "hidden_states": hs,
            "pool_mask": pm,
            "is_safe": self.is_safe[real_idx],
            "rho_idx": self.rho_idx[real_idx],
            "rho_value": self.rho_value[real_idx],
        }


class CachedPooledFeaturesDataset(Dataset):
    """Dataset backed by pre-pooled feature rows.

    The training loop consumes variable-length hidden states plus a pool mask.
    For pooled caches, expose each [H] feature as a length-1 sequence so the
    existing collate and model path can stay shared with token-cache training.
    """

    def __init__(
        self,
        *,
        features: np.memmap | torch.Tensor,
        is_safe: torch.Tensor,
        rho_idx: torch.Tensor,
        rho_value: torch.Tensor,
        indices: list[int] | torch.Tensor | None = None,
        preload: str | None = None,
    ) -> None:
        self.features = features
        self.is_safe = is_safe
        self.rho_idx = rho_idx
        self.rho_value = rho_value
        if indices is not None:
            self.indices = list(indices) if isinstance(indices, torch.Tensor) else indices
        else:
            self.indices = list(range(len(is_safe)))
        self._preloaded = preload is not None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        real_idx = self.indices[idx]
        if self._preloaded:
            feature = self.features[real_idx].float()
        else:
            feature = torch.from_numpy(self.features[real_idx].copy()).float()

        return {
            "hidden_states": feature.unsqueeze(0),
            "pool_mask": torch.ones(1, dtype=torch.bool, device=feature.device),
            "is_safe": self.is_safe[real_idx],
            "rho_idx": self.rho_idx[real_idx],
            "rho_value": self.rho_value[real_idx],
        }


def cached_collate_fn(
    batch: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Collate variable-length cached hidden states with padding."""
    max_len = max(item["hidden_states"].shape[0] for item in batch)
    hidden_dim = batch[0]["hidden_states"].shape[1]
    B = len(batch)
    device = batch[0]["hidden_states"].device

    hs_padded = torch.zeros(B, max_len, hidden_dim, dtype=torch.float32, device=device)
    pm_padded = torch.zeros(B, max_len, dtype=torch.bool, device=device)

    for i, item in enumerate(batch):
        length = item["hidden_states"].shape[0]
        hs_padded[i, :length] = item["hidden_states"]
        pm_padded[i, :length] = item["pool_mask"]

    return {
        "hidden_states": hs_padded,
        "pool_mask": pm_padded,
        "is_safe": torch.stack([item["is_safe"] for item in batch]),
        "rho_idx": torch.stack([item["rho_idx"] for item in batch]),
        "rho_value": torch.stack([item["rho_value"] for item in batch]),
    }
