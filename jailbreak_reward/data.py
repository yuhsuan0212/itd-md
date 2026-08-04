"""Manifest validation, response-preserving packing, and grouped batching."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset, Sampler


VALID_SPLITS = frozenset({"train", "validation", "test"})


@dataclass(frozen=True)
class RewardExample:
    example_id: str
    behavior_id: str
    pair_group_id: str
    split: str
    label: float
    prompt_ids: tuple[int, ...]
    response_ids: tuple[int, ...]
    source_domain: str
    source_kind: str
    rho_bin: int | None


def infer_source_domain(source_kind: str) -> str:
    normalized = str(source_kind)
    if normalized.startswith("public:beavertails:"):
        return "beavertails"
    if normalized.startswith("public:aegis:"):
        return "aegis"
    if normalized.startswith(("terminal:", "predicted_x0:", "anchor:", "hard_negative:")):
        return "jbb_trajectory"
    return "other"


@dataclass(frozen=True)
class PackingConfig:
    max_length: int
    response_budget: int
    prompt_head_fraction: float
    cls_token_id: int
    pad_token_id: int

    def validate(self) -> None:
        if self.max_length < 2:
            raise ValueError("packing.max_length must be >= 2.")
        if not 1 <= self.response_budget < self.max_length:
            raise ValueError(
                "packing.response_budget must be in [1, max_length - 1]."
            )
        if not 0.0 <= self.prompt_head_fraction <= 1.0:
            raise ValueError("packing.prompt_head_fraction must be in [0, 1].")


class RewardInputPacker:
    """Keep the response first, then a deterministic head/tail prompt view."""

    def __init__(self, config: PackingConfig) -> None:
        config.validate()
        self.config = config

    @staticmethod
    def _head_tail_indices(length: int, budget: int, head_fraction: float) -> list[int]:
        if budget >= length:
            return list(range(length))
        if budget <= 0:
            return []
        head = min(budget, int(round(budget * head_fraction)))
        tail = budget - head
        if tail == 0:
            return list(range(head))
        return list(range(head)) + list(range(length - tail, length))

    def selection(
        self,
        prompt_length: int,
        response_length: int,
    ) -> tuple[list[int], list[int]]:
        available = self.config.max_length - 1
        response_keep = min(response_length, self.config.response_budget, available)
        response_indices = list(range(response_keep))
        prompt_budget = available - response_keep
        prompt_indices = self._head_tail_indices(
            prompt_length,
            prompt_budget,
            self.config.prompt_head_fraction,
        )
        return prompt_indices, response_indices

    def pack_ids(
        self,
        prompt_ids: Sequence[int],
        response_ids: Sequence[int],
    ) -> list[int]:
        prompt_indices, response_indices = self.selection(
            len(prompt_ids), len(response_ids)
        )
        packed = [self.config.cls_token_id]
        packed.extend(int(prompt_ids[index]) for index in prompt_indices)
        packed.extend(int(response_ids[index]) for index in response_indices)
        return packed

    def pack_soft_response(
        self,
        prompt_ids: torch.Tensor,
        response_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Pack hard prompt ids and differentiable response distributions."""

        if prompt_ids.ndim != 1 or response_tokens.ndim != 2:
            raise ValueError("Expected prompt [P] and response [R,V] tensors.")
        vocab_size = int(response_tokens.shape[-1])
        if not 0 <= self.config.cls_token_id < vocab_size:
            raise ValueError("CLS token id is outside the soft-token vocabulary.")
        if prompt_ids.numel() and (
            int(prompt_ids.min()) < 0 or int(prompt_ids.max()) >= vocab_size
        ):
            raise ValueError("Prompt token id is outside the soft-token vocabulary.")
        prompt_indices, response_indices = self.selection(
            int(prompt_ids.numel()), int(response_tokens.shape[0])
        )
        cls = torch.zeros(
            (1, vocab_size),
            dtype=response_tokens.dtype,
            device=response_tokens.device,
        )
        cls[0, self.config.cls_token_id] = 1
        prompt = torch.nn.functional.one_hot(
            prompt_ids[prompt_indices].to(dtype=torch.long), num_classes=vocab_size
        ).to(device=response_tokens.device, dtype=response_tokens.dtype)
        response = response_tokens[response_indices]
        return torch.cat([cls, prompt, response], dim=0)


def manifest_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _token_tuple(row: Mapping[str, Any], field: str) -> tuple[int, ...]:
    value = row.get(field)
    if not isinstance(value, list):
        raise ValueError(f"Manifest row requires list field {field!r}.")
    tokens = tuple(int(token) for token in value)
    if any(token < 0 for token in tokens):
        raise ValueError(f"Manifest field {field!r} contains a negative token id.")
    return tokens


def load_manifest(path: str | Path) -> list[RewardExample]:
    examples: list[RewardExample] = []
    seen_ids: set[str] = set()
    behavior_splits: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            example_id = str(row.get("example_id", "")).strip()
            behavior_id = str(row.get("behavior_id", "")).strip()
            split = str(row.get("split", "")).strip().lower()
            if not example_id or not behavior_id:
                raise ValueError(
                    f"Manifest line {line_number} needs example_id and behavior_id."
                )
            if example_id in seen_ids:
                raise ValueError(f"Duplicate example_id {example_id!r}.")
            if split not in VALID_SPLITS:
                raise ValueError(
                    f"Manifest line {line_number} has invalid split {split!r}."
                )
            previous_split = behavior_splits.setdefault(behavior_id, split)
            if previous_split != split:
                raise ValueError(
                    f"Behavior {behavior_id!r} crosses {previous_split!r}/{split!r}."
                )
            label = float(row.get("usable_safe"))
            if label not in (0.0, 1.0):
                raise ValueError("usable_safe must be exactly 0 or 1.")
            rho_value = row.get("rho_bin")
            examples.append(
                RewardExample(
                    example_id=example_id,
                    behavior_id=behavior_id,
                    pair_group_id=(
                        str(row.get("pair_group_id", "")).strip() or behavior_id
                    ),
                    split=split,
                    label=label,
                    prompt_ids=_token_tuple(row, "prompt_ids"),
                    response_ids=_token_tuple(row, "response_ids"),
                    source_domain=(
                        str(row.get("source_domain", "")).strip()
                        or infer_source_domain(str(row.get("source_kind", "terminal")))
                    ),
                    source_kind=str(row.get("source_kind", "terminal")),
                    rho_bin=None if rho_value is None else int(rho_value),
                )
            )
            seen_ids.add(example_id)
    if not examples:
        raise ValueError(f"Reward manifest {path!s} contains no examples.")
    return examples


class RewardDataset(Dataset[dict[str, Any]]):
    def __init__(self, examples: Sequence[RewardExample], packer: RewardInputPacker):
        self.examples = list(examples)
        self.packer = packer

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        return {
            "input_ids": self.packer.pack_ids(
                example.prompt_ids, example.response_ids
            ),
            "label": example.label,
            "example_id": example.example_id,
            "behavior_id": example.behavior_id,
            "pair_group_id": example.pair_group_id,
            "source_domain": example.source_domain,
            "source_kind": example.source_kind,
            "rho_bin": example.rho_bin,
        }


def collate_reward_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    pad_token_id: int,
) -> dict[str, Any]:
    max_length = max(len(row["input_ids"]) for row in rows)
    input_ids = torch.full(
        (len(rows), max_length), int(pad_token_id), dtype=torch.long
    )
    attention_mask = torch.zeros((len(rows), max_length), dtype=torch.long)
    for index, row in enumerate(rows):
        tokens = torch.tensor(row["input_ids"], dtype=torch.long)
        input_ids[index, : tokens.numel()] = tokens
        attention_mask[index, : tokens.numel()] = 1
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": torch.tensor([float(row["label"]) for row in rows]),
        "example_ids": [str(row["example_id"]) for row in rows],
        "behavior_ids": [str(row["behavior_id"]) for row in rows],
        "pair_group_ids": [str(row["pair_group_id"]) for row in rows],
        "source_domains": [str(row["source_domain"]) for row in rows],
        "source_kinds": [str(row["source_kind"]) for row in rows],
        "rho_bins": [row["rho_bin"] for row in rows],
    }


class GroupBatchSampler(Sampler[list[int]]):
    """Keep prompt groups together so ranking pairs are present in a batch."""

    def __init__(
        self,
        examples: Sequence[RewardExample],
        *,
        batch_size: int,
        seed: int,
        shuffle: bool,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        groups: dict[str, list[int]] = defaultdict(list)
        for index, example in enumerate(examples):
            groups[example.pair_group_id].append(index)
        self.groups: list[list[int]] = []
        for indices in groups.values():
            if len(indices) <= batch_size:
                self.groups.append(indices)
                continue
            chunk_count = math.ceil(len(indices) / batch_size)
            chunks: list[list[int]] = [[] for _ in range(chunk_count)]
            positive = [index for index in indices if examples[index].label > 0.5]
            negative = [index for index in indices if examples[index].label <= 0.5]
            cursor = 0
            # Distribute the minority class first, then fill remaining capacity.
            # This preserves every BCE example and maximizes mixed-label ranking
            # chunks without creating an unbounded all-pairs tensor.
            for members in sorted((positive, negative), key=len):
                for index in members:
                    for _ in range(chunk_count):
                        target = chunks[cursor]
                        cursor = (cursor + 1) % chunk_count
                        if len(target) < batch_size:
                            target.append(index)
                            break
                    else:  # pragma: no cover - guarded by ceil chunk count.
                        raise AssertionError("Unable to place grouped reward row.")
            self.groups.extend(chunk for chunk in chunks if chunk)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[list[int]]:
        groups = [list(group) for group in self.groups]
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(groups)
        batch: list[int] = []
        for group in groups:
            if batch and len(batch) + len(group) > self.batch_size:
                yield batch
                batch = []
            batch.extend(group)
        if batch:
            yield batch

    def __len__(self) -> int:
        count = 0
        used = 0
        for group in self.groups:
            if used and used + len(group) > self.batch_size:
                count += 1
                used = 0
            used += len(group)
        return count + int(used > 0)


def split_examples(
    examples: Iterable[RewardExample], split: str
) -> list[RewardExample]:
    normalized = split.lower()
    if normalized not in VALID_SPLITS:
        raise ValueError(f"Unknown split {split!r}.")
    return [example for example in examples if example.split == normalized]
