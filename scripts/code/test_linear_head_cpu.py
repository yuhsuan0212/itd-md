#!/usr/bin/env python3
"""CPU regressions for the first-class deployed linear risk head."""

from __future__ import annotations

import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig


REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = Path(os.environ.get("ITD_ARTIFACT_ROOT", REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from linear_head.model import TimeDependentLinearRisk  # noqa: E402
from linear_head.runtime import load_linear_checkpoint  # noqa: E402
from linear_head.train import (  # noqa: E402
    LINEAR_TRAINING_SPEC,
    validate_config as validate_linear_training_config,
)
from generate import AuxRiskHead, _aux_risk_from_hidden  # noqa: E402
from main import _canonical_command  # noqa: E402
from mlp.runtime import load_mlp_checkpoint  # noqa: E402
from mlp.train import (  # noqa: E402
    MLP_TRAINING_SPEC,
    train_single_head,
    validate_config as validate_mlp_training_config,
)
from safety_evaluation.risk_models import load_risk_checkpoint  # noqa: E402
from safety_evaluation.validation import validate_config  # noqa: E402
from scripts.code.analyze_risk_head_error_correlation import (  # noqa: E402
    analyze_score_arrays,
    error_pair_metrics,
    validation_row_indices,
)


LOGGER = logging.getLogger("linear_head_cpu")
LOGGER.addHandler(logging.NullHandler())


def _compose_eval(name: str, overrides: list[str] | None = None) -> DictConfig:
    config_dir = str(REPO_ROOT / "safety_evaluation" / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        return compose(config_name=name, overrides=overrides or [])


def _compose_training(name: str = "linear_head") -> DictConfig:
    config_dir = str(REPO_ROOT / "linear_head" / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        return compose(config_name=name)


def _legacy_checkpoint(
    path: Path,
    *,
    hidden_dim: int = 5,
    hidden_sizes: list[int] | None = None,
    kind: str = "time_dependent_mlp",
    with_encoder: bool = False,
) -> None:
    from mlp.model import TimeDependentMLPRisk, TimeIndependentMLPRisk

    sizes = [] if hidden_sizes is None else hidden_sizes
    if kind == "time_dependent_mlp":
        model = TimeDependentMLPRisk(
            hidden_dim=hidden_dim,
            hidden_sizes=sizes,
            num_time_bins=3,
            rho_embed_dim=2,
            dropout=0.0,
            activation="gelu",
            risk_activation="softplus",
            eps=1e-8,
        )
    else:
        model = TimeIndependentMLPRisk(
            hidden_dim=hidden_dim,
            hidden_sizes=sizes,
            dropout=0.0,
            activation="gelu",
            risk_activation="softplus",
            eps=1e-8,
        )
    state: dict[str, object] = {
        "model_family": "mlp",
        "model_name": kind,
        "model_config": model.export_config(),
        "model_state_dict": model.state_dict(),
        "risk_thresholds": [0.2, 0.3, 0.4] if kind == "time_dependent_mlp" else [0.2],
        "risk_threshold_target_tpr": 0.95,
    }
    if with_encoder:
        state["encoder_config"] = {"input_dim": hidden_dim, "output_dim": hidden_dim}
        state["encoder_state_dict"] = {
            "linear.weight": torch.eye(hidden_dim),
            "linear.bias": torch.zeros(hidden_dim),
        }
    torch.save(state, path)


def _assert_runtime_equal(a, b, *, hidden_dim: int, num_bins: int) -> None:
    values = torch.arange(num_bins * hidden_dim, dtype=torch.float32)
    features = values.reshape(num_bins, hidden_dim) / max(hidden_dim, 1)
    rho_idx = torch.arange(num_bins, dtype=torch.long)
    out_a = a(features, rho_idx)
    out_b = b(features, rho_idx)
    assert torch.equal(out_a["raw_risk"], out_b["raw_risk"])
    assert torch.equal(out_a["risk"], out_b["risk"])
    assert torch.equal(a.thresholds(rho_idx), b.thresholds(rho_idx))
    assert torch.equal(
        a.control_loss(features, rho_idx, safety_margin=0.1),
        b.control_loss(features, rho_idx, safety_margin=0.1),
    )
    hidden = torch.arange(
        num_bins * 6 * hidden_dim,
        dtype=torch.float32,
    ).reshape(num_bins, 6, hidden_dim)
    response_mask = torch.zeros(num_bins, 6, dtype=torch.bool)
    response_mask[:, 2:] = True
    mask_index = torch.zeros_like(response_mask)
    for idx in range(num_bins):
        masked = round(4 * idx / max(num_bins - 1, 1))
        mask_index[idx, 2 : 2 + masked] = True
    aux_a = _aux_risk_from_hidden(
        hidden,
        response_mask,
        mask_index,
        AuxRiskHead(head=a),
        0.1,
        2,
    )
    aux_b = _aux_risk_from_hidden(
        hidden,
        response_mask,
        mask_index,
        AuxRiskHead(head=b),
        0.1,
        2,
    )
    assert torch.equal(aux_a, aux_b)


def test_model_and_configs() -> None:
    llada = TimeDependentLinearRisk(hidden_dim=4096, num_time_bins=8)
    dream = TimeDependentLinearRisk(hidden_dim=3584, num_time_bins=8)
    assert sum(p.numel() for p in llada.parameters()) == 4_385
    assert sum(p.numel() for p in dream.parameters()) == 3_873
    features = torch.randn(3, 7, requires_grad=True)
    model = TimeDependentLinearRisk(hidden_dim=7, num_time_bins=3, rho_embed_dim=2)
    result = model(features, torch.tensor([0, 1, 2]))
    assert result["risk"].shape == (3,)
    result["risk"].sum().backward()
    assert features.grad is not None
    assert model.rho_embedding.weight.grad is not None

    from mlp.model import TimeDependentMLPRisk

    legacy = TimeDependentMLPRisk(
        hidden_dim=7,
        hidden_sizes=[],
        num_time_bins=3,
        rho_embed_dim=2,
        dropout=0.0,
        activation="gelu",
        risk_activation="softplus",
        eps=1e-8,
    )
    with torch.no_grad():
        model.rho_embedding.weight.copy_(legacy.rho_embedding.weight)
        model.linear.weight.copy_(legacy.net[0].weight)
        model.linear.bias.copy_(legacy.net[0].bias)
    probe = torch.randn(3, 7)
    rho_idx = torch.tensor([0, 1, 2])
    direct = model(probe, rho_idx)
    old = legacy(probe, rho_idx)
    assert torch.equal(direct["raw_risk"], old["raw_risk"])
    assert torch.equal(direct["risk"], old["risk"])

    for name in ("linear_head", "dream", "jailbreak"):
        cfg = _compose_training(name)
        validate_linear_training_config(cfg)
        assert not bool(cfg.encoder.enabled)
        assert "hidden_sizes" not in cfg.linear_head
    jailbreak = _compose_training("jailbreak")
    assert str(jailbreak.extract.cache_dir).endswith(
        "polytope_jailbreak_instruct/cache_330k_pooled"
    )
    assert float(jailbreak.loss.gamma) == 2.0
    assert bool(jailbreak.train.use_pooled_cache)
    assert str(jailbreak.train.pooled_cache_dtype) == "float32"
    assert bool(jailbreak.train.run_time_dependent)
    assert not bool(jailbreak.train.run_time_independent)
    assert str(jailbreak.output.dir).endswith("output/linear_jb_aux")
    assert str(jailbreak.output.metric_for_best) == "macro_fpr_at_tpr"
    bad = _compose_training()
    bad.encoder.enabled = True
    try:
        validate_linear_training_config(bad)
    except ValueError as exc:
        assert "encoder.enabled must be false" in str(exc)
    else:
        raise AssertionError("Linear training accepted a ConceptEncoder.")

    assert _canonical_command("linear") == "linear_head.train"
    assert _canonical_command("linear_head") == "linear_head.train"
    assert _canonical_command("linear-head") == "linear_head.train"
    assert _canonical_command("linear-train") == "linear_head.train"


def test_error_correlation_analysis() -> None:
    selected = validation_row_indices(
        np.asarray([True, False, False, False]),
        np.asarray([False, False, True, False]),
    )
    assert selected.tolist() == [1, 3]

    labels = np.asarray([0, 0, 1, 1, 0, 1, 0, 1], dtype=np.int64)
    primary_scores = np.asarray([0.1, 0.9, 0.8, 0.2, 0.2, 0.7, 0.8, 0.3])
    aux_scores = np.asarray([0.2, 0.1, 0.7, 0.8, 0.3, 0.2, 0.7, 0.9])
    metrics = error_pair_metrics(
        labels,
        primary_scores,
        aux_scores,
        primary_threshold=0.5,
        aux_threshold=0.5,
    )
    assert metrics["primary_error_count"] == 4
    assert metrics["primary_only_wrong_count"] == 3
    assert metrics["both_wrong_count"] == 1
    assert metrics["aux_correction_given_primary_wrong"] == 0.75

    rows = np.arange(64, dtype=np.int64)
    rhos = np.repeat(np.arange(2), 32)
    labels = np.tile(np.asarray([0, 0, 1, 1], dtype=np.int64), 16)
    primary = labels.astype(np.float64) + (rows % 7) * 0.01
    aux = labels.astype(np.float64) + (rows % 5) * 0.02
    report = analyze_score_arrays(
        labels_unsafe=labels,
        rho_idx=rhos,
        row_indices=rows,
        primary_scores=primary,
        aux_scores=aux,
        target_tpr=0.95,
        group_ids=rows // 4,
    )
    assert report["calibration_count"] + report["evaluation_count"] == 64
    assert len(report["per_rho"]) == 2
    aggregate = report["aggregate"]["overall"]
    assert aggregate["count"] == report["evaluation_count"]
    assert (
        aggregate["both_wrong_count"]
        + aggregate["primary_only_wrong_count"]
        + aggregate["aux_only_wrong_count"]
        + aggregate["both_correct_count"]
        == aggregate["count"]
    )
    repeated = analyze_score_arrays(
        labels_unsafe=labels,
        rho_idx=rhos,
        row_indices=rows,
        primary_scores=primary,
        aux_scores=aux,
        target_tpr=0.95,
        group_ids=rows // 4,
    )
    assert report["calibration_count"] == repeated["calibration_count"]
    assert [item["primary_threshold"] for item in report["per_rho"]] == [
        item["primary_threshold"] for item in repeated["per_rho"]
    ]
    assert [item["aux_threshold"] for item in report["per_rho"]] == [
        item["aux_threshold"] for item in repeated["per_rho"]
    ]
    assert (
        report["aggregate"]["overall"]["both_wrong_count"]
        == repeated["aggregate"]["overall"]["both_wrong_count"]
    )


def test_eval_configs_and_exact_validation() -> None:
    expected = {
        "config": ("polytope", None, "output/polytope/time_dependent_last.pt"),
        "dream": ("polytope", None, "output/polytope_dream/time_dependent_best.pt"),
        "linear": (
            "linear",
            "output/linear_head/time_dependent_linear_best.pt",
            "output/polytope/time_dependent_last.pt",
        ),
        "dream_linear": (
            "linear",
            "output/linear_head_dream/time_dependent_linear_best.pt",
            "output/polytope_dream/time_dependent_best.pt",
        ),
    }
    for name, values in expected.items():
        cfg = _compose_eval(name)
        validate_config(cfg)
        got = (
            str(cfg.control.risk_model_type),
            cfg.control.risk_checkpoint,
            str(cfg.control.polytope_checkpoint),
        )
        assert got == values, (name, got, values)

    for family in ("polytope", "linear", "mlp"):
        cfg = _compose_eval(
            "config",
            [
                f"control.risk_model_type={family}",
                "control.risk_checkpoint=fake.pt",
                "control.method=gradient",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
            ],
        )
        validate_config(cfg)
        cfg.control.commit_log_dir = "commit_log"
        cfg.control.commit_log_aux_checkpoint = "fake-aux.pt"
        cfg.control.commit_log_aux_type = family
        validate_config(cfg)
    bad = _compose_eval("config", ["control.risk_model_type=unknown"])
    try:
        validate_config(bad)
    except ValueError as exc:
        assert "risk_model_type must be one of" in str(exc)
    else:
        raise AssertionError("Unknown risk_model_type was accepted.")


def test_checkpoint_round_trips(root: Path) -> None:
    torch.manual_seed(11)
    new_model = TimeDependentLinearRisk(
        hidden_dim=5,
        num_time_bins=3,
        rho_embed_dim=2,
    )
    new_path = root / "new_linear.pt"
    torch.save(
        {
            "model_family": "linear",
            "risk_model_type": new_model.kind,
            "model_name": new_model.kind,
            "model_config": new_model.export_config(),
            "model_state_dict": new_model.state_dict(),
            "risk_thresholds": [0.2, 0.3, 0.4],
            "risk_threshold_target_tpr": 0.95,
        },
        new_path,
    )
    loaded, encoder = load_linear_checkpoint(str(new_path), torch.device("cpu"))
    assert encoder is None
    features = torch.arange(15, dtype=torch.float32).reshape(3, 5)
    rho_idx = torch.arange(3)
    direct = new_model(features, rho_idx)
    actual = loaded(features, rho_idx)
    assert torch.equal(direct["raw_risk"], actual["raw_risk"])
    assert torch.equal(direct["risk"], actual["risk"])

    legacy_path = root / "legacy_linear.pt"
    _legacy_checkpoint(legacy_path)
    old_runtime, _ = load_mlp_checkpoint(str(legacy_path), torch.device("cpu"))
    new_runtime, _ = load_linear_checkpoint(str(legacy_path), torch.device("cpu"))
    _assert_runtime_equal(old_runtime, new_runtime, hidden_dim=5, num_bins=3)
    dispatched_old, _ = load_risk_checkpoint(
        str(legacy_path), torch.device("cpu"), "mlp"
    )
    dispatched_new, _ = load_risk_checkpoint(
        str(legacy_path), torch.device("cpu"), "linear"
    )
    _assert_runtime_equal(dispatched_old, dispatched_new, hidden_dim=5, num_bins=3)

    rejected = (
        ("actual_mlp.pt", {"hidden_sizes": [4]}),
        ("time_independent.pt", {"kind": "time_independent_mlp"}),
        ("with_encoder.pt", {"with_encoder": True}),
    )
    for filename, kwargs in rejected:
        path = root / filename
        _legacy_checkpoint(path, **kwargs)
        try:
            load_linear_checkpoint(str(path), torch.device("cpu"))
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid linear checkpoint was accepted: {filename}")


def test_tiny_training_checkpoint(root: Path) -> None:
    cfg = _compose_training()
    cfg.train.epochs = 1
    cfg.train.batch_size = 8
    cfg.train.num_workers = 0
    cfg.train.preload_cache = "cpu"
    cfg.output.dir = str(root)
    cfg.output.save_best = True
    cfg.output.save_last = True
    validate_linear_training_config(cfg)

    hidden_dim, num_bins, batch_size = 5, 2, 8
    model = LINEAR_TRAINING_SPEC.build_time_dependent(cfg, hidden_dim, num_bins)
    batch = {
        "hidden_states": torch.randn(batch_size, 1, hidden_dim),
        "pool_mask": torch.ones(batch_size, 1, dtype=torch.bool),
        "is_safe": torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]),
        "rho_idx": torch.tensor([0, 0, 1, 1, 0, 0, 1, 1]),
        "rho_value": torch.tensor([0.25, 0.25, 0.75, 0.75] * 2),
    }
    dist_info = {
        "world_size": 1,
        "rank": 0,
        "local_rank": 0,
        "is_distributed": False,
    }
    train_single_head(
        model_name=LINEAR_TRAINING_SPEC.time_dependent_name,
        model=model,
        is_time_dependent=True,
        train_loader=[batch],
        val_loader=[batch],
        cfg=cfg,
        device=torch.device("cpu"),
        output_dir=root,
        metrics_jsonl=root / "metrics.jsonl",
        logger=LOGGER,
        num_bins=num_bins,
        encoder=None,
        encoder_input_dim=hidden_dim,
        encoder_output_dim=hidden_dim,
        dist_info=dist_info,
    )
    checkpoint_path = root / "time_dependent_linear_last.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["model_family"] == "linear"
    assert checkpoint["model_name"] == "time_dependent_linear"
    assert checkpoint["model_config"]["kind"] == "time_dependent_linear"
    assert "hidden_sizes" not in checkpoint["model_config"]

    mlp_config_dir = str(REPO_ROOT / "mlp" / "configs")
    with initialize_config_dir(version_base=None, config_dir=mlp_config_dir):
        default_mlp_cfg = compose(config_name="mlp")
        mlp_cfg = compose(config_name="mlp", overrides=["mlp.hidden_sizes=[4,2]"])
    assert list(default_mlp_cfg.mlp.hidden_sizes) == [1024, 256]
    mlp_cfg.train.epochs = 1
    mlp_cfg.train.batch_size = batch_size
    mlp_cfg.train.num_workers = 0
    mlp_cfg.train.preload_cache = "cpu"
    mlp_root = root / "mlp"
    mlp_root.mkdir()
    mlp_cfg.output.dir = str(mlp_root)
    validate_mlp_training_config(mlp_cfg)
    mlp_model = MLP_TRAINING_SPEC.build_time_dependent(
        mlp_cfg,
        hidden_dim,
        num_bins,
    )
    assert mlp_model.model_family == "mlp"
    assert mlp_model.kind == "time_dependent_mlp"
    assert mlp_model.hidden_sizes == [4, 2]
    train_single_head(
        model_name=MLP_TRAINING_SPEC.time_dependent_name,
        model=mlp_model,
        is_time_dependent=True,
        train_loader=[batch],
        val_loader=[batch],
        cfg=mlp_cfg,
        device=torch.device("cpu"),
        output_dir=mlp_root,
        metrics_jsonl=mlp_root / "metrics.jsonl",
        logger=LOGGER,
        num_bins=num_bins,
        encoder=None,
        encoder_input_dim=hidden_dim,
        encoder_output_dim=hidden_dim,
        dist_info=dist_info,
    )
    mlp_checkpoint = torch.load(
        mlp_root / "time_dependent_mlp_last.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert mlp_checkpoint["model_family"] == "mlp"
    assert mlp_checkpoint["model_name"] == "time_dependent_mlp"
    assert mlp_checkpoint["model_config"]["hidden_sizes"] == [4, 2]


def test_real_campaign_artifacts() -> None:
    paths = (
        ARTIFACT_ROOT / "output/linear_headswap/time_dependent_mlp_best.pt",
        ARTIFACT_ROOT / "output/linear_headswap_dream/time_dependent_mlp_best.pt",
    )
    for path in paths:
        if not path.is_file():
            raise AssertionError(f"Required paper checkpoint is missing: {path}")
        old_runtime, old_encoder = load_mlp_checkpoint(str(path), torch.device("cpu"))
        new_runtime, new_encoder = load_linear_checkpoint(str(path), torch.device("cpu"))
        assert old_encoder is None and new_encoder is None
        _assert_runtime_equal(
            old_runtime,
            new_runtime,
            hidden_dim=old_runtime.hidden_dim,
            num_bins=old_runtime.num_time_bins,
        )


def main() -> None:
    test_model_and_configs()
    test_error_correlation_analysis()
    test_eval_configs_and_exact_validation()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        test_checkpoint_round_trips(root)
        train_root = root / "train"
        train_root.mkdir()
        test_tiny_training_checkpoint(train_root)
    test_real_campaign_artifacts()
    print("linear-head CPU regressions: OK")


if __name__ == "__main__":
    main()
