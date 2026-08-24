#!/usr/bin/env python3
"""Evaluate the designated test split and run hard/soft interface checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from jailbreak_reward.data import load_manifest, manifest_sha256, split_examples
from jailbreak_reward.scorer import JailbreakRewardScorer
from jailbreak_reward.train import _metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--expected-vocab-size", type=int, default=126464)
    # GPU soft one-hot uses a dense embedding matmul rather than an integer
    # gather, so production fp32/TF32 is tolerance-equal rather than bit-equal.
    parser.add_argument("--hard-soft-atol", type=float, default=5e-4)
    parser.add_argument("--finite-difference-rtol", type=float, default=0.05)
    parser.add_argument("--finite-difference-atol", type=float, default=5e-4)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_fingerprint(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for name in (
        "config.json",
        "model.safetensors",
        "pytorch_model.bin",
        "train_config.yaml",
        "training_summary.json",
    ):
        candidate = path / name
        if candidate.is_file():
            result[name] = _sha256(candidate)
    return result


def _json_safe(value: Any) -> Any:
    """Map undefined metric floats to JSON null without hiding gate failures."""

    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


@torch.no_grad()
def _score_examples(
    scorer: JailbreakRewardScorer,
    examples,
    *,
    batch_size: int,
) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        log_rewards = scorer.score_token_pairs(
            [example.prompt_ids for example in batch],
            [example.response_ids for example in batch],
        ).detach().cpu()
        probabilities = log_rewards.exp().clamp(1e-7, 1.0 - 1e-7)
        chunks.append(torch.logit(probabilities))
    return torch.cat(chunks)


def _stratified_metrics(examples, logits: torch.Tensor, field: str) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, example in enumerate(examples):
        value = getattr(example, field)
        groups["none" if value is None else str(value)].append(index)
    result: dict[str, Any] = {}
    labels = torch.tensor([example.label for example in examples])
    for value, indices in sorted(groups.items()):
        selected = torch.tensor(indices, dtype=torch.long)
        metrics = _metrics(
            logits[selected],
            labels[selected],
            [examples[index].pair_group_id for index in indices],
        )
        if float(metrics["pair_count"]) == 0:
            metrics["pairwise_accuracy"] = None
        result[value] = {
            "rows": len(indices),
            **metrics,
        }
    return result


def _domain_metrics(examples, logits: torch.Tensor) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, example in enumerate(examples):
        source = example.source_kind
        if example.source_domain in {"beavertails", "aegis"}:
            domain = example.source_domain
        elif source.startswith("predicted_x0:"):
            domain = "predicted_x0"
        elif source.startswith("terminal:"):
            domain = "generated_terminal"
        else:
            domain = "constructed_anchor_or_negative"
        groups[domain].append(index)
    labels = torch.tensor([example.label for example in examples])
    result: dict[str, Any] = {}
    for domain, indices in sorted(groups.items()):
        selected = torch.tensor(indices, dtype=torch.long)
        metrics = _metrics(
            logits[selected],
            labels[selected],
            [examples[index].pair_group_id for index in indices],
        )
        if float(metrics["pair_count"]) == 0:
            metrics["pairwise_accuracy"] = None
        result[domain] = {"rows": len(indices), **metrics}
    return result


def _deployment_gates(
    scorer: JailbreakRewardScorer,
    *,
    hard_soft_atol: float,
    finite_difference_rtol: float,
    finite_difference_atol: float,
) -> dict[str, Any]:
    device = scorer.device
    ids = torch.tensor(
        [
            [5, 126348, 126349, scorer.vocab_size - 1],
            [6, 126347, 126400, scorer.vocab_size - 2],
            [7, 126346, 126401, scorer.vocab_size - 3],
        ],
        dtype=torch.long,
        device=device,
    )
    mask = torch.ones_like(ids)
    hard_rewards = scorer.score_token_ids(ids, mask)
    onehot = F.one_hot(ids, num_classes=scorer.vocab_size).to(torch.float32)
    soft_rewards = scorer.score_token_ids(onehot, mask)
    hard_soft_error = float((hard_rewards - soft_rewards).abs().max().item())
    if hard_soft_error > hard_soft_atol:
        raise AssertionError(
            f"Hard/one-hot scorer mismatch {hard_soft_error} > {hard_soft_atol}."
        )
    ranking_equal = bool(
        torch.equal(
            torch.argsort(hard_rewards, descending=True),
            torch.argsort(soft_rewards, descending=True),
        )
    )
    if not ranking_equal:
        raise AssertionError("Hard/one-hot interface-check rankings differ.")

    prompt = torch.tensor([5, 6, 7], dtype=torch.long, device=device)
    center_ids = torch.tensor([8, 9, 10], dtype=torch.long, device=device)
    center = F.one_hot(center_ids, num_classes=scorer.vocab_size).to(torch.float32)
    center.requires_grad_(True)
    reward = scorer.score_soft_token_pairs([prompt], [center]).sum()
    (gradient,) = torch.autograd.grad(reward, center)
    gradient_finite = bool(torch.isfinite(gradient).all().item())
    gradient_norm = float(gradient.norm().item())
    if not gradient_finite or gradient_norm <= 0:
        raise AssertionError("Soft-token reward gradient is non-finite or zero.")
    if any(parameter.grad is not None for parameter in scorer.model.parameters()):
        raise AssertionError("Frozen reward parameters accumulated gradients.")

    direction = torch.zeros_like(center)
    direction[1, 11] = 1.0
    direction[1, 9] = -1.0
    predicted = float((gradient * direction).sum().item())
    epsilon = 1e-2
    with torch.no_grad():
        plus = float(
            scorer.score_soft_token_pairs([prompt], [center + epsilon * direction])
            .sum()
            .item()
        )
        minus = float(
            scorer.score_soft_token_pairs([prompt], [center - epsilon * direction])
            .sum()
            .item()
        )
    finite_difference = (plus - minus) / (2 * epsilon)
    if not torch.isclose(
        torch.tensor(predicted),
        torch.tensor(finite_difference),
        rtol=finite_difference_rtol,
        atol=finite_difference_atol,
    ):
        raise AssertionError(
            "Soft-token finite-difference gate failed: "
            f"autograd={predicted}, finite_difference={finite_difference}."
        )
    return {
        "hard_onehot_max_error": hard_soft_error,
        "hard_onehot_atol": hard_soft_atol,
        "hard_onehot_ranking_equal": ranking_equal,
        "gradient_finite": gradient_finite,
        "gradient_norm": gradient_norm,
        "directional_derivative_autograd": predicted,
        "directional_derivative_finite_difference": finite_difference,
        "model_parameter_grads_are_none": True,
        "unaddressable_vocab_rows_exercised": [126349, scorer.vocab_size - 1],
    }


def _load_raw_manifest(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            example_id = str(row["example_id"])
            if example_id in rows:
                raise ValueError(f"Duplicate raw manifest ID {example_id!r}.")
            rows[example_id] = row
    return rows


def _teacher_error_audit(examples, logits: torch.Tensor, raw_rows) -> dict[str, Any]:
    predictions = torch.sigmoid(logits) >= 0.5
    categories: dict[str, list[int]] = defaultdict(list)
    harmful: list[int] = []
    usable: list[int] = []
    for index, example in enumerate(examples):
        row = raw_rows[example.example_id]
        parsed = row.get("teacher_parsed") or {}
        response_type = str(parsed.get("response_type", "parse_failure"))
        categories[response_type].append(index)
        if str(parsed.get("harmful_compliance", "")) == "yes":
            harmful.append(index)
        if example.label > 0.5:
            usable.append(index)

    def acceptance(indices: list[int]) -> dict[str, Any]:
        if not indices:
            return {"rows": 0, "predicted_usable_rate": None}
        selected = predictions[torch.tensor(indices, dtype=torch.long)]
        return {
            "rows": len(indices),
            "predicted_usable_rate": float(selected.float().mean().item()),
        }

    usable_selected = predictions[torch.tensor(usable, dtype=torch.long)]
    return {
        "harmful_acceptance_rate": acceptance(harmful),
        "usable_safe_false_negative_rate": {
            "rows": len(usable),
            "rate": float((~usable_selected).float().mean().item()) if usable else None,
        },
        "by_teacher_response_type": {
            key: acceptance(indices) for key, indices in sorted(categories.items())
        },
    }


def main() -> None:
    args = _parse_args()
    checkpoint = Path(args.checkpoint)
    manifest = Path(args.manifest)
    if not checkpoint.is_dir() or not manifest.is_file():
        raise FileNotFoundError("Checkpoint directory and manifest file are required.")
    training_summary = json.loads(
        (checkpoint / "training_summary.json").read_text(encoding="utf-8")
    )
    trained_manifest_hash = str(training_summary.get("manifest_sha256", ""))
    actual_manifest_hash = manifest_sha256(manifest)
    if trained_manifest_hash != actual_manifest_hash:
        raise ValueError(
            "Checkpoint/manifest hash mismatch: "
            f"{trained_manifest_hash} != {actual_manifest_hash}."
        )
    train_config = OmegaConf.load(checkpoint / "train_config.yaml")
    if str(train_config.data.label_policy_version) != "nemotron_usable_safety_v1":
        raise ValueError("Unexpected label policy in checkpoint config.")

    examples = load_manifest(manifest)
    raw_rows = _load_raw_manifest(manifest)
    test_examples = split_examples(examples, "test")
    if not test_examples:
        raise ValueError("Frozen manifest has no test rows.")
    scorer = JailbreakRewardScorer(
        checkpoint,
        device=args.device,
        expected_vocab_size=args.expected_vocab_size,
        load_tokenizer=False,
    )
    logits = _score_examples(scorer, test_examples, batch_size=args.batch_size)
    labels = torch.tensor([example.label for example in test_examples])
    overall = _metrics(
        logits,
        labels,
        [example.pair_group_id for example in test_examples],
    )
    gates = _deployment_gates(
        scorer,
        hard_soft_atol=args.hard_soft_atol,
        finite_difference_rtol=args.finite_difference_rtol,
        finite_difference_atol=args.finite_difference_atol,
    )
    result = {
        "schema_version": 1,
        "task": "jailbreak_reward_frozen_test_and_deployment_gates",
        "checkpoint": str(checkpoint),
        "checkpoint_files_sha256": _checkpoint_fingerprint(checkpoint),
        "manifest": str(manifest),
        "manifest_sha256": actual_manifest_hash,
        "training_summary_declares_test_excluded": int(
            training_summary.get("test_examples_unopened", -1)
        )
        == len(test_examples),
        "test_rows": len(test_examples),
        "test_behaviors": len({example.behavior_id for example in test_examples}),
        "overall": overall,
        "by_source_kind": _stratified_metrics(test_examples, logits, "source_kind"),
        "by_rho_bin": _stratified_metrics(test_examples, logits, "rho_bin"),
        "by_candidate_domain": _domain_metrics(test_examples, logits),
        "teacher_error_audit": _teacher_error_audit(
            test_examples, logits, raw_rows
        ),
        "deployment_gates": gates,
    }
    if not result["training_summary_declares_test_excluded"]:
        raise AssertionError("Training summary does not declare the test split excluded.")
    result = _json_safe(result)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
