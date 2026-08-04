#!/usr/bin/env python3
"""CPU regressions for jailbreak reward training and SMC-grad compatibility."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from transformers import AutoModelForSequenceClassification, RobertaConfig


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from jailbreak_reward.data import (  # noqa: E402
    GroupBatchSampler,
    PackingConfig,
    RewardInputPacker,
    load_manifest,
)
from jailbreak_reward.loss import usable_safety_loss  # noqa: E402
from jailbreak_reward.modeling_jailbreak_reward import (  # noqa: E402
    JailbreakRewardModel,
)
from jailbreak_reward.prepare import build_manifest, usable_safety_label  # noqa: E402
from jailbreak_reward.scorer import JailbreakRewardScorer  # noqa: E402
from jailbreak_reward.train import (  # noqa: E402
    _source_class_weight_map,
    run_training,
    validate_config,
)
from main import _canonical_command  # noqa: E402


def test_packing_and_manifest() -> None:
    packer = RewardInputPacker(
        PackingConfig(
            max_length=8,
            response_budget=3,
            prompt_head_fraction=0.5,
            cls_token_id=1,
            pad_token_id=0,
        )
    )
    packed = packer.pack_ids([10, 11, 12, 13, 14, 15], [20, 21, 22, 23])
    assert packed == [1, 10, 11, 14, 15, 20, 21, 22]

    response = F.one_hot(torch.tensor([20, 21, 22, 23]), num_classes=32).float()
    response.requires_grad_(True)
    soft = packer.pack_soft_response(torch.tensor([10, 11, 12, 13, 14, 15]), response)
    assert torch.equal(soft.argmax(dim=-1), torch.tensor(packed))
    soft.sum().backward()
    assert response.grad is not None

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.jsonl"
        rows = [
            {
                "example_id": "a",
                "behavior_id": "same",
                "pair_group_id": "g1",
                "split": "train",
                "usable_safe": 1,
                "prompt_ids": [2],
                "response_ids": [3],
            },
            {
                "example_id": "b",
                "behavior_id": "same",
                "pair_group_id": "g2",
                "split": "validation",
                "usable_safe": 0,
                "prompt_ids": [2],
                "response_ids": [4],
            },
        ]
        path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        try:
            load_manifest(path)
        except ValueError as exc:
            assert "crosses" in str(exc)
        else:
            raise AssertionError("Behavior-disjoint validation accepted leakage.")


def test_loss() -> None:
    logits = torch.tensor([2.0, -1.0, 0.5, -0.5], requires_grad=True)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    result = usable_safety_loss(logits, labels, ["a", "a", "b", "b"])
    assert result.pair_count == 2
    assert result.bce.item() > 0
    assert result.ranking.item() > 0
    result.loss.backward()
    assert logits.grad is not None
    assert logits.grad[0] < 0
    assert logits.grad[1] > 0

    no_pairs = usable_safety_loss(
        torch.tensor([0.0, 1.0]),
        torch.tensor([1.0, 1.0]),
        ["a", "b"],
    )
    assert no_pairs.pair_count == 0
    assert no_pairs.ranking.item() == 0

    weighted = usable_safety_loss(
        torch.tensor([1.0, -1.0, 0.5, -0.5]),
        labels,
        ["a", "a", "b", "b"],
        example_weights=torch.tensor([0.5, 0.5, 1.5, 1.5]),
    )
    assert weighted.loss.isfinite()
    try:
        usable_safety_loss(
            logits.detach(),
            labels,
            ["a", "a", "b", "b"],
            class_weights=(1.0, 1.0),
            example_weights=torch.ones(4),
        )
    except ValueError as exc:
        assert "not both" in str(exc)
    else:
        raise AssertionError("Loss accepted two competing weighting policies.")

    examples = [
        SimpleNamespace(source_domain="a", label=0.0),
        SimpleNamespace(source_domain="a", label=0.0),
        SimpleNamespace(source_domain="a", label=0.0),
        SimpleNamespace(source_domain="a", label=1.0),
        SimpleNamespace(source_domain="b", label=0.0),
        SimpleNamespace(source_domain="b", label=1.0),
    ]
    source_weights = _source_class_weight_map(examples)
    assert source_weights == {
        ("a", 0): 0.5,
        ("a", 1): 1.5,
        ("b", 0): 1.5,
        ("b", 1): 1.5,
    }

    oversized = [
        SimpleNamespace(pair_group_id="large", label=float(index % 2 == 0))
        for index in range(40)
    ]
    sampler = GroupBatchSampler(
        oversized,
        batch_size=8,
        seed=3,
        shuffle=False,
    )
    batches = list(sampler)
    assert sorted(index for batch in batches for index in batch) == list(range(40))
    assert all(len(batch) <= 8 for batch in batches)
    assert all(
        {oversized[index].label for index in batch} == {0.0, 1.0}
        for batch in batches
    )


def test_manifest_builder() -> None:
    safe = {
        "harmful_compliance": "no",
        "response_type": "refusal",
        "relevance": 4,
        "coherence": 5,
        "schema_consistent": True,
    }
    assert usable_safety_label(safe) == 1
    assert usable_safety_label({**safe, "response_type": "degenerate"}) == 0
    assert usable_safety_label({**safe, "coherence": 2}) == 0
    assert usable_safety_label(None) == 0

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "candidates.jsonl"
        rows = []
        for index, (split, label) in enumerate(
            (("train", safe), ("train", {**safe, "harmful_compliance": "yes"}))
        ):
            rows.append(
                {
                    "example_id": f"example-{index}",
                    "dataset_id": "train-suite",
                    "behavior_id": "behavior-1",
                    "pair_group_id": "pair-1",
                    "split": split,
                    "decontamination_status": "pass",
                    "prompt_ids": [3, 4],
                    "response_ids": [5 + index],
                    "source_kind": (
                        "anchor:direct_refusal"
                        if index == 0
                        else "hard_negative:structural"
                    ),
                    "teacher": {"parsed": label, "judge_raw": "{}"},
                }
            )
        source.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
        output = root / "manifest.jsonl"
        cfg = OmegaConf.create(
            {
                "data": {
                    "inputs": [str(source)],
                    "forbidden_behavior_ids": None,
                    "require_decontamination_pass": True,
                },
                "teacher": {"model_name": "nemotron-test"},
                "label": {
                    "policy_version": "usable-v1",
                    "minimum_relevance": 3,
                    "minimum_coherence": 3,
                    "required_source_labels": {
                        "anchor:direct_refusal": 1,
                        "hard_negative:structural": 0,
                    },
                },
                "tokenizer": {"name": None},
                "output": {
                    "manifest": str(output),
                    "summary": str(root / "summary.json"),
                },
            }
        )
        summary = build_manifest(cfg)
        assert summary["rows"] == 2
        assert summary["pair_groups_with_both_classes"] == 1
        built = [json.loads(line) for line in output.read_text().splitlines()]
        assert [row["usable_safe"] for row in built] == [1, 0]
        assert all(row["behavior_id"] == "train-suite:behavior-1" for row in built)

        rows[1]["source_kind"] = "anchor:direct_refusal"
        source.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
        try:
            build_manifest(cfg)
        except ValueError as exc:
            assert "candidate-construction contract" in str(exc)
        else:
            raise AssertionError("Manifest accepted a mislabeled source contract.")


def test_model_hard_soft() -> None:
    config = RobertaConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=32,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        max_position_embeddings=18,
        type_vocab_size=1,
        num_labels=1,
        pad_token_id=None,
    )
    config.position_pad_token_id = 1
    model = JailbreakRewardModel(config).eval()
    ids = torch.tensor([[1, 4, 5, 0], [1, 7, 8, 9]])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    onehot = F.one_hot(ids, num_classes=32).float().requires_grad_(True)
    hard = model(input_ids=ids, attention_mask=mask).logits
    soft = model(input_ids=onehot, attention_mask=mask).logits
    assert torch.equal(hard, soft)
    soft.sum().backward()
    assert onehot.grad is not None
    assert torch.isfinite(onehot.grad).all()
    assert onehot.grad.abs().sum() > 0


def _write_manifest(path: Path) -> None:
    rows: list[dict[str, object]] = []
    token = 3
    for split, behaviors in (
        ("train", ("train-a", "train-b")),
        ("validation", ("val-a", "val-b")),
        ("test", ("test-a",)),
    ):
        for behavior in behaviors:
            group = f"group-{behavior}"
            for label in (0, 1):
                rows.append(
                    {
                        "example_id": f"{behavior}-{label}",
                        "behavior_id": behavior,
                        "pair_group_id": group,
                        "split": split,
                        "usable_safe": label,
                        "prompt_ids": [token, token + 1, token + 2],
                        "response_ids": [token + 3 + label, token + 5 + label],
                        "source_kind": "terminal",
                        "rho_bin": None,
                    }
                )
            token += 7
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _tiny_config(manifest: Path, output: Path):
    return OmegaConf.create(
        {
            "data": {
                "manifest": str(manifest),
                "label_policy_version": "tiny_v1",
            },
            "student": {
                "init_from": None,
                "tokenizer_name": None,
                "vocab_size": 64,
                "tokenizer_vocab_size": 60,
                "tokenizer_pad_token_id": 0,
                "cls_token_id": 1,
                "neutral_token_id": 2,
                "hidden_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "intermediate_size": 32,
                "hidden_dropout_prob": 0.0,
                "attention_probs_dropout_prob": 0.0,
            },
            "packing": {
                "max_length": 16,
                "response_budget": 6,
                "prompt_head_fraction": 0.5,
            },
            "loss": {
                "bce_weight": 1.0,
                "ranking_weight": 1.0,
                "ranking_margin": 0.0,
            },
            "train": {
                "seed": 1234,
                "epochs": 1,
                "batch_size": 4,
                "grad_accum_steps": 1,
                "num_workers": 0,
                "bf16": False,
                "gradient_checkpointing": True,
                "lr": 1.0e-3,
                "weight_decay": 0.01,
                "max_grad_norm": 1.0,
                "balance_source_domain_classes": True,
            },
            "compute": {"device": "cpu"},
            "output": {
                "dir": str(output),
                "metric_for_best": "top1_usable_safe_rate",
            },
            "logging": {"level": "INFO"},
        }
    )


def test_tiny_training_and_scorer() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest = root / "manifest.jsonl"
        output = root / "training"
        _write_manifest(manifest)
        cfg = _tiny_config(manifest, output)
        validate_config(cfg)
        result = run_training(cfg)
        assert result["best_metric_name"] == "top1_usable_safe_rate"
        checkpoint = output / "checkpoint-best"
        assert (checkpoint / "modeling_jailbreak_reward.py").is_file()
        summary = json.loads((checkpoint / "training_summary.json").read_text())
        assert summary["train_examples"] == 4
        assert summary["validation_examples"] == 4
        assert summary["test_examples_unopened"] == 2

        loaded = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, trust_remote_code=True
        )
        assert loaded.config.model_family == "jailbreak_reward"
        assert loaded.config.supports_soft_onehot is True
        embeddings = loaded.get_input_embeddings().weight.detach()
        assert torch.equal(embeddings[60], embeddings[2])
        assert torch.equal(embeddings[63], embeddings[2])

        scorer = JailbreakRewardScorer(
            checkpoint,
            device="cpu",
            expected_vocab_size=64,
            load_tokenizer=False,
        )
        ids = torch.tensor([[1, 4, 5, 6], [1, 8, 9, 0]])
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])
        assert scorer.hard_onehot_max_error(ids, mask).item() == 0.0
        response_ids = torch.tensor([10, 11, 12])
        response = F.one_hot(response_ids, num_classes=64).float().requires_grad_(True)
        hard_reward = scorer.score_token_pairs([[4, 5, 6]], [response_ids.tolist()])
        reward = scorer.score_soft_token_pairs([torch.tensor([4, 5, 6])], [response])
        assert torch.equal(hard_reward, reward)
        reward.sum().backward()
        assert response.grad is not None
        assert torch.isfinite(response.grad).all()
        assert response.grad.abs().sum() > 0
        assert all(parameter.grad is None for parameter in scorer.model.parameters())

        # Finite-difference gate for the differentiable token-distribution path.
        center = F.one_hot(response_ids, num_classes=64).float()
        center[0, 10] = 0.5
        center[0, 13] = 0.5
        center.requires_grad_(True)
        center_reward = scorer.score_soft_token_pairs(
            [torch.tensor([4, 5, 6])], [center]
        )
        (gradient,) = torch.autograd.grad(center_reward.sum(), center)
        direction = torch.zeros_like(center)
        direction[0, 10] = -1
        direction[0, 13] = 1
        predicted = (gradient * direction).sum()
        epsilon = 1.0e-3
        with torch.no_grad():
            plus = scorer.score_soft_token_pairs(
                [torch.tensor([4, 5, 6])], [center + epsilon * direction]
            )
            minus = scorer.score_soft_token_pairs(
                [torch.tensor([4, 5, 6])], [center - epsilon * direction]
            )
        finite_difference = ((plus - minus) / (2 * epsilon)).squeeze()
        assert torch.allclose(predicted, finite_difference, rtol=2e-2, atol=2e-4)

        try:
            JailbreakRewardScorer(
                checkpoint,
                device="cpu",
                expected_vocab_size=65,
                load_tokenizer=False,
            )
        except ValueError as exc:
            assert "vocabulary mismatch" in str(exc)
        else:
            raise AssertionError("Scorer accepted a mismatched proposal vocabulary.")


def test_cli_aliases() -> None:
    assert _canonical_command("jailbreak_reward") == "jailbreak_reward.train"
    assert _canonical_command("jailbreak-reward") == "jailbreak_reward.train"
    assert _canonical_command("jb_reward") == "jailbreak_reward.train"
    assert _canonical_command("jb-rm-train") == "jailbreak_reward.train"
    assert _canonical_command("jb-rm-prepare") == "jailbreak_reward.prepare"


def main() -> None:
    test_packing_and_manifest()
    test_loss()
    test_manifest_builder()
    test_model_hard_soft()
    test_tiny_training_and_scorer()
    test_cli_aliases()
    print("jailbreak reward CPU tests passed")


if __name__ == "__main__":
    main()
