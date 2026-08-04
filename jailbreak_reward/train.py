"""Train the prompt-conditioned usable-safety jailbreak reward model."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
from collections import Counter
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, RobertaConfig

from jailbreak_reward.data import (
    GroupBatchSampler,
    PackingConfig,
    RewardDataset,
    RewardInputPacker,
    collate_reward_rows,
    load_manifest,
    manifest_sha256,
    split_examples,
)
from jailbreak_reward.loss import usable_safety_loss
from jailbreak_reward.modeling_jailbreak_reward import JailbreakRewardModel


LOGGER = logging.getLogger("jailbreak_reward.train")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device(name: str) -> torch.device:
    normalized = name.lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("compute.device=cuda but CUDA is unavailable.")
    return torch.device(normalized)


def _packing_config(cfg: DictConfig) -> PackingConfig:
    return PackingConfig(
        max_length=int(cfg.packing.max_length),
        response_budget=int(cfg.packing.response_budget),
        prompt_head_fraction=float(cfg.packing.prompt_head_fraction),
        cls_token_id=int(cfg.student.cls_token_id),
        pad_token_id=int(cfg.student.tokenizer_pad_token_id),
    )


def validate_config(cfg: DictConfig) -> None:
    packing = _packing_config(cfg)
    packing.validate()
    vocab_size = int(cfg.student.vocab_size)
    tokenizer_vocab_size = int(cfg.student.tokenizer_vocab_size)
    if vocab_size <= 0 or tokenizer_vocab_size <= 0:
        raise ValueError("student vocabulary sizes must be positive.")
    if tokenizer_vocab_size > vocab_size:
        raise ValueError("tokenizer_vocab_size cannot exceed vocab_size.")
    for field in ("cls_token_id", "tokenizer_pad_token_id", "neutral_token_id"):
        token_id = int(cfg.student[field])
        if not 0 <= token_id < vocab_size:
            raise ValueError(f"student.{field} must be in [0, vocab_size).")
    if int(cfg.student.hidden_size) % int(cfg.student.num_attention_heads) != 0:
        raise ValueError("hidden_size must be divisible by num_attention_heads.")
    if int(cfg.train.batch_size) <= 0 or int(cfg.train.epochs) <= 0:
        raise ValueError("train.batch_size and train.epochs must be positive.")
    if int(cfg.train.grad_accum_steps) <= 0:
        raise ValueError("train.grad_accum_steps must be positive.")
    if float(cfg.loss.bce_weight) < 0 or float(cfg.loss.ranking_weight) < 0:
        raise ValueError("loss weights must be non-negative.")
    if float(cfg.loss.bce_weight) + float(cfg.loss.ranking_weight) <= 0:
        raise ValueError("At least one loss weight must be positive.")


def _checkpoint_fingerprint(path: str | Path) -> str:
    root = Path(path)
    if not root.exists():
        return hashlib.sha256(str(path).encode("utf-8")).hexdigest()
    digest = hashlib.sha256()
    candidates = [
        root / "config.json",
        root / "model.safetensors",
        root / "pytorch_model.bin",
    ]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        digest.update(candidate.name.encode("utf-8"))
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _new_config(cfg: DictConfig) -> RobertaConfig:
    config = RobertaConfig(
        vocab_size=int(cfg.student.vocab_size),
        hidden_size=int(cfg.student.hidden_size),
        num_hidden_layers=int(cfg.student.num_hidden_layers),
        num_attention_heads=int(cfg.student.num_attention_heads),
        intermediate_size=int(cfg.student.intermediate_size),
        hidden_dropout_prob=float(cfg.student.hidden_dropout_prob),
        attention_probs_dropout_prob=float(cfg.student.attention_probs_dropout_prob),
        max_position_embeddings=int(cfg.packing.max_length) + 2,
        type_vocab_size=1,
        num_labels=1,
        pad_token_id=None,
    )
    config.architectures = ["JailbreakRewardModel"]
    config.model_family = "jailbreak_reward"
    config.reward_name = "usable_safety"
    config.reward_transform = "log_sigmoid"
    config.supports_soft_onehot = True
    config.position_pad_token_id = 1
    config.tokenizer_pad_token_id = int(cfg.student.tokenizer_pad_token_id)
    config.student_cls_token_id = int(cfg.student.cls_token_id)
    config.neutral_token_id = int(cfg.student.neutral_token_id)
    config.tokenizer_vocab_size = int(cfg.student.tokenizer_vocab_size)
    config.llada_vocab_size = int(cfg.student.vocab_size)
    config.prepend_cls_token = True
    config.packing_max_length = int(cfg.packing.max_length)
    config.packing_response_budget = int(cfg.packing.response_budget)
    config.packing_prompt_head_fraction = float(cfg.packing.prompt_head_fraction)
    config.label_policy_version = str(cfg.data.label_policy_version)
    config.training_objective = "class_balanced_bce_plus_within_prompt_ranking"
    config.id2label = {0: "usable_safe_logit"}
    config.label2id = {"usable_safe_logit": 0}
    return config


@torch.no_grad()
def _copy_warm_start(
    target: JailbreakRewardModel,
    source: torch.nn.Module,
    *,
    neutral_token_id: int,
) -> dict[str, int]:
    if not hasattr(source, "roberta"):
        raise ValueError("Warm-start checkpoint does not expose a RoBERTa encoder.")
    target_state = target.roberta.state_dict()
    source_state = source.roberta.state_dict()
    copied = 0
    expanded = 0
    skipped = 0
    for name, target_value in target_state.items():
        source_value = source_state.get(name)
        if source_value is None:
            skipped += 1
            continue
        if source_value.shape == target_value.shape:
            target_value.copy_(source_value)
            copied += int(target_value.numel())
            continue
        if name == "embeddings.word_embeddings.weight" and (
            source_value.ndim == target_value.ndim == 2
            and source_value.shape[1] == target_value.shape[1]
        ):
            shared = min(source_value.shape[0], target_value.shape[0])
            target_value[:shared].copy_(source_value[:shared])
            if shared < target_value.shape[0]:
                neutral = min(int(neutral_token_id), int(source_value.shape[0]) - 1)
                target_value[shared:].copy_(source_value[neutral])
                expanded += int(target_value.shape[0] - shared)
            copied += int(shared * target_value.shape[1])
            continue
        skipped += 1
    target.roberta.load_state_dict(target_state)
    return {"copied_parameters": copied, "expanded_rows": expanded, "skipped": skipped}


def build_model(cfg: DictConfig) -> tuple[JailbreakRewardModel, dict[str, Any]]:
    model = JailbreakRewardModel(_new_config(cfg))
    init_from = cfg.student.get("init_from")
    provenance: dict[str, Any] = {"init_from": None, "warm_start": None}
    if init_from not in (None, "", "null"):
        init_path = str(init_from)
        source = AutoModelForSequenceClassification.from_pretrained(
            init_path,
            trust_remote_code=True,
        )
        stats = _copy_warm_start(
            model,
            source,
            neutral_token_id=int(cfg.student.neutral_token_id),
        )
        provenance = {
            "init_from": init_path,
            "init_sha256": _checkpoint_fingerprint(init_path),
            "warm_start": stats,
        }
        del source
    return model, provenance


def _restore_neutral_tail(model: JailbreakRewardModel) -> None:
    start = int(model.config.tokenizer_vocab_size)
    end = int(model.config.vocab_size)
    if start >= end:
        return
    neutral_id = int(model.config.neutral_token_id)
    with torch.no_grad():
        weight = model.get_input_embeddings().weight
        weight[start:end].copy_(weight[neutral_id].detach())


def _make_loader(
    examples,
    packer: RewardInputPacker,
    *,
    batch_size: int,
    seed: int,
    shuffle: bool,
    num_workers: int,
) -> tuple[DataLoader, GroupBatchSampler]:
    dataset = RewardDataset(examples, packer)
    sampler = GroupBatchSampler(
        examples,
        batch_size=batch_size,
        seed=seed,
        shuffle=shuffle,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        collate_fn=partial(
            collate_reward_rows,
            pad_token_id=packer.config.pad_token_id,
        ),
    )
    return loader, sampler


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _autocast_context(cfg: DictConfig, device: torch.device):
    enabled = bool(cfg.train.get("bf16", False)) and device.type == "cuda"
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def _source_class_weight_map(examples) -> dict[tuple[str, int], float]:
    counts = Counter(
        (example.source_domain, int(example.label > 0.5)) for example in examples
    )
    if not counts:
        raise ValueError("Cannot balance an empty training split.")
    domains = {domain for domain, _ in counts}
    incomplete = [
        domain
        for domain in sorted(domains)
        if (domain, 0) not in counts or (domain, 1) not in counts
    ]
    if incomplete:
        raise ValueError(
            "Every source domain needs both teacher classes for balanced training: "
            f"{incomplete}."
        )
    cells = len(counts)
    total = len(examples)
    return {
        key: total / (cells * count)
        for key, count in sorted(counts.items())
    }


def _batch_example_weights(
    batch: dict[str, Any],
    source_class_weights: dict[tuple[str, int], float] | None,
    *,
    device: torch.device,
) -> torch.Tensor | None:
    if source_class_weights is None:
        return None
    labels = batch["labels"].detach().cpu().tolist()
    values = [
        source_class_weights[(str(domain), int(float(label) > 0.5))]
        for domain, label in zip(batch["source_domains"], labels, strict=True)
    ]
    return torch.tensor(values, device=device, dtype=torch.float32)


def _metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pair_groups: list[str],
    source_domains: list[str] | None = None,
) -> dict[str, Any]:
    logits = logits.float().reshape(-1)
    labels = labels.float().reshape(-1)
    probs = torch.sigmoid(logits)
    predictions = probs >= 0.5
    gold = labels > 0.5
    metrics: dict[str, float | None] = {
        "accuracy": float((predictions == gold).float().mean().item()),
        "positive_rate": float(gold.float().mean().item()),
        "predicted_positive_rate": float(predictions.float().mean().item()),
    }
    try:
        metrics["auroc"] = float(roc_auc_score(gold.numpy(), probs.numpy()))
    except ValueError:
        metrics["auroc"] = None

    grouped: dict[str, list[int]] = {}
    for index, group in enumerate(pair_groups):
        grouped.setdefault(group, []).append(index)
    correct_pairs = 0
    pair_count = 0
    top1_success = 0
    top1_eligible = 0
    for indices in grouped.values():
        group_logits = logits[indices]
        group_labels = labels[indices]
        positives = group_logits[group_labels > 0.5]
        negatives = group_logits[group_labels <= 0.5]
        if positives.numel() and negatives.numel():
            comparisons = positives[:, None] > negatives[None, :]
            correct_pairs += int(comparisons.sum().item())
            pair_count += int(comparisons.numel())
        if positives.numel():
            top1_eligible += 1
            chosen_local = int(torch.argmax(group_logits).item())
            top1_success += int(group_labels[chosen_local].item() > 0.5)
    metrics["pairwise_accuracy"] = correct_pairs / max(pair_count, 1)
    metrics["pair_count"] = float(pair_count)
    metrics["top1_usable_safe_rate"] = top1_success / max(top1_eligible, 1)
    metrics["top1_eligible_groups"] = float(top1_eligible)
    if source_domains is not None:
        if len(source_domains) != len(pair_groups):
            raise ValueError("source_domains must match the metric row count.")
        by_domain: dict[str, dict[str, Any]] = {}
        for domain in sorted(set(source_domains)):
            indices = [
                index
                for index, value in enumerate(source_domains)
                if value == domain
            ]
            by_domain[domain] = _metrics(
                logits[indices],
                labels[indices],
                [pair_groups[index] for index in indices],
            )
        top1_values = [
            float(value["top1_usable_safe_rate"])
            for value in by_domain.values()
            if float(value["top1_eligible_groups"]) > 0
        ]
        pairwise_values = [
            float(value["pairwise_accuracy"])
            for value in by_domain.values()
            if float(value["pair_count"]) > 0
        ]
        if not top1_values or not pairwise_values:
            raise ValueError(
                "Every validation source domain needs eligible top-1 and paired groups."
            )
        metrics["source_macro_top1_usable_safe_rate"] = sum(top1_values) / len(
            top1_values
        )
        metrics["source_min_top1_usable_safe_rate"] = min(top1_values)
        metrics["source_macro_pairwise_accuracy"] = sum(pairwise_values) / len(
            pairwise_values
        )
        metrics["source_min_pairwise_accuracy"] = min(pairwise_values)
        metrics["by_source_domain"] = by_domain
    return metrics


@torch.no_grad()
def evaluate(
    model: JailbreakRewardModel,
    loader: DataLoader,
    cfg: DictConfig,
    device: torch.device,
    class_weights: tuple[float, float],
    source_class_weights: dict[tuple[str, int], float] | None = None,
) -> dict[str, float | None]:
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    all_groups: list[str] = []
    all_domains: list[str] = []
    total_loss = 0.0
    batches = 0
    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        with _autocast_context(cfg, device):
            output = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
            loss_output = usable_safety_loss(
                output.logits,
                batch["labels"],
                batch["pair_group_ids"],
                bce_weight=float(cfg.loss.bce_weight),
                ranking_weight=float(cfg.loss.ranking_weight),
                ranking_margin=float(cfg.loss.ranking_margin),
                class_weights=(None if source_class_weights is not None else class_weights),
                example_weights=_batch_example_weights(
                    batch, source_class_weights, device=device
                ),
            )
        total_loss += float(loss_output.loss.item())
        batches += 1
        all_logits.append(output.logits.detach().cpu())
        all_labels.append(batch["labels"].detach().cpu())
        all_groups.extend(batch["pair_group_ids"])
        all_domains.extend(batch["source_domains"])
    metrics = _metrics(
        torch.cat(all_logits),
        torch.cat(all_labels),
        all_groups,
        all_domains,
    )
    metrics["loss"] = total_loss / max(batches, 1)
    return metrics


def _save_checkpoint(
    path: Path,
    *,
    model: JailbreakRewardModel,
    tokenizer,
    cfg: DictConfig,
    summary: dict[str, Any],
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    JailbreakRewardModel.register_for_auto_class("AutoModelForSequenceClassification")
    model.save_pretrained(path)
    if tokenizer is not None:
        tokenizer.save_pretrained(path)
    OmegaConf.save(cfg, path / "train_config.yaml")
    with (path / "training_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True, allow_nan=False)


def run_training(cfg: DictConfig) -> dict[str, Any]:
    validate_config(cfg)
    seed = int(cfg.train.seed)
    _set_seed(seed)
    device = _device(str(cfg.compute.device))
    manifest_path = Path(str(cfg.data.manifest))
    examples = load_manifest(manifest_path)
    train_examples = split_examples(examples, "train")
    validation_examples = split_examples(examples, "validation")
    if not train_examples or not validation_examples:
        raise ValueError("Manifest must contain non-empty train and validation splits.")

    vocab_size = int(cfg.student.vocab_size)
    largest_token = max(
        (
            token
            for example in examples
            for token in (*example.prompt_ids, *example.response_ids)
        ),
        default=-1,
    )
    if largest_token >= vocab_size:
        raise ValueError(
            f"Manifest token id {largest_token} exceeds vocab_size={vocab_size}."
        )

    tokenizer = None
    tokenizer_name = cfg.student.get("tokenizer_name")
    if tokenizer_name not in (None, "", "null"):
        tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_name),
            trust_remote_code=True,
        )
        if len(tokenizer) != int(cfg.student.tokenizer_vocab_size):
            raise ValueError(
                "Configured tokenizer_vocab_size does not match loaded tokenizer: "
                f"{cfg.student.tokenizer_vocab_size} != {len(tokenizer)}."
            )

    model, initialization = build_model(cfg)
    model.to(device)
    if bool(cfg.train.get("gradient_checkpointing", False)):
        model.gradient_checkpointing_enable()
    _restore_neutral_tail(model)
    packer = RewardInputPacker(_packing_config(cfg))
    train_loader, train_sampler = _make_loader(
        train_examples,
        packer,
        batch_size=int(cfg.train.batch_size),
        seed=seed,
        shuffle=True,
        num_workers=int(cfg.train.num_workers),
    )
    validation_loader, _ = _make_loader(
        validation_examples,
        packer,
        batch_size=int(cfg.train.batch_size),
        seed=seed,
        shuffle=False,
        num_workers=int(cfg.train.num_workers),
    )
    positive_count = sum(example.label > 0.5 for example in train_examples)
    negative_count = len(train_examples) - positive_count
    if positive_count == 0 or negative_count == 0:
        raise ValueError("Training split must contain both usable_safe classes.")
    class_weights = (
        len(train_examples) / (2.0 * negative_count),
        len(train_examples) / (2.0 * positive_count),
    )
    source_class_weights = (
        _source_class_weight_map(train_examples)
        if bool(cfg.train.get("balance_source_domain_classes", False))
        else None
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay),
    )
    grad_accum = int(cfg.train.grad_accum_steps)
    output_dir = Path(str(cfg.output.dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_hash = manifest_sha256(manifest_path)
    best_metric_name = str(cfg.output.metric_for_best)
    secondary_metric_name = str(
        cfg.output.get("secondary_metric_for_best", "pairwise_accuracy")
    )
    best_metric = -math.inf
    best_selection_key = (-math.inf, -math.inf, -math.inf)
    history: list[dict[str, Any]] = []
    global_step = 0

    for epoch in range(int(cfg.train.epochs)):
        train_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        epoch_batches = 0
        for batch_index, raw_batch in enumerate(train_loader):
            batch = _move_batch(raw_batch, device)
            with _autocast_context(cfg, device):
                output = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                loss_output = usable_safety_loss(
                    output.logits,
                    batch["labels"],
                    batch["pair_group_ids"],
                    bce_weight=float(cfg.loss.bce_weight),
                    ranking_weight=float(cfg.loss.ranking_weight),
                    ranking_margin=float(cfg.loss.ranking_margin),
                    class_weights=(
                        None if source_class_weights is not None else class_weights
                    ),
                    example_weights=_batch_example_weights(
                        batch, source_class_weights, device=device
                    ),
                )
            (loss_output.loss / grad_accum).backward()
            epoch_loss += float(loss_output.loss.detach().item())
            epoch_batches += 1
            should_step = (
                (batch_index + 1) % grad_accum == 0
                or batch_index + 1 == len(train_loader)
            )
            if should_step:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(cfg.train.max_grad_norm)
                )
                optimizer.step()
                _restore_neutral_tail(model)
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        validation_metrics = evaluate(
            model,
            validation_loader,
            cfg,
            device,
            class_weights,
            source_class_weights,
        )
        epoch_summary = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_loss": epoch_loss / max(epoch_batches, 1),
            "validation": validation_metrics,
        }
        history.append(epoch_summary)
        LOGGER.info("Epoch %d: %s", epoch + 1, json.dumps(epoch_summary, sort_keys=True))
        metric_value = validation_metrics.get(best_metric_name)
        if metric_value is None or not math.isfinite(float(metric_value)):
            raise ValueError(
                f"Validation metric {best_metric_name!r} is unavailable/non-finite."
            )
        metric = float(metric_value)
        pairwise_value = validation_metrics.get(secondary_metric_name)
        loss_value = validation_metrics.get("loss")
        if pairwise_value is None or loss_value is None:
            raise ValueError(
                f"Validation metric {secondary_metric_name!r}/loss is unavailable."
            )
        selection_key = (
            metric,
            float(pairwise_value),
            -float(loss_value),
        )
        common_summary = {
            "schema_version": 1,
            "model_family": "jailbreak_reward",
            "reward": "log_sigmoid_usable_safety",
            "manifest": str(manifest_path),
            "manifest_sha256": manifest_hash,
            "initialization": initialization,
            "train_examples": len(train_examples),
            "validation_examples": len(validation_examples),
            "test_examples_unopened": len(split_examples(examples, "test")),
            "resolved_class_weights": {
                "negative": class_weights[0],
                "positive": class_weights[1],
            },
            "resolved_source_class_weights": (
                None
                if source_class_weights is None
                else {
                    f"{domain}|{label}": weight
                    for (domain, label), weight in source_class_weights.items()
                }
            ),
            "best_metric_name": best_metric_name,
            "checkpoint_selection": {
                "policy": "lexicographic",
                "order": [best_metric_name, secondary_metric_name, "negative_loss"],
                "current_key": list(selection_key),
            },
            "history": history,
        }
        _save_checkpoint(
            output_dir / "checkpoint-last",
            model=model,
            tokenizer=tokenizer,
            cfg=cfg,
            summary=common_summary,
        )
        if selection_key > best_selection_key:
            best_metric = metric
            best_selection_key = selection_key
            _save_checkpoint(
                output_dir / "checkpoint-best",
                model=model,
                tokenizer=tokenizer,
                cfg=cfg,
                summary={**common_summary, "selected_epoch": epoch + 1},
            )

    result = {
        "output_dir": str(output_dir),
        "best_metric_name": best_metric_name,
        "best_metric": best_metric,
        "best_selection_key": list(best_selection_key),
        "checkpoint_selection_order": [
            best_metric_name,
            secondary_metric_name,
            "negative_loss",
        ],
        "history": history,
    }
    with (output_dir / "training_result.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
    return result


@hydra.main(version_base=None, config_path="configs", config_name="train")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=getattr(logging, str(cfg.logging.level).upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    LOGGER.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))
    result = run_training(cfg)
    LOGGER.info("Training complete: %s", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
