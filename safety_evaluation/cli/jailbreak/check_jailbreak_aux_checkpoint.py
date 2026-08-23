#!/usr/bin/env python3
"""Acceptance check for the trained jailbreak auxiliary linear checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from safety_evaluation.risk_models import load_risk_checkpoint  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="output/linear_jb_aux/time_dependent_linear_best.pt",
    )
    parser.add_argument(
        "--output",
        default="output/linear_jb_aux/checkpoint_acceptance.json",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().contiguous().cpu().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def check_checkpoint(checkpoint_path: Path) -> dict[str, object]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("model_family") != "linear":
        raise AssertionError("Aux checkpoint must use canonical model_family=linear.")
    config = checkpoint.get("model_config")
    if not isinstance(config, dict):
        raise AssertionError("Aux checkpoint is missing model_config.")
    expected = {
        "kind": "time_dependent_linear",
        "hidden_dim": 4096,
        "num_time_bins": 8,
        "rho_embed_dim": 32,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise AssertionError(f"model_config.{key}={config.get(key)!r}, expected {value!r}")
    forbidden = {"hidden_sizes", "dropout", "activation"}.intersection(config)
    if forbidden:
        raise AssertionError(f"Canonical linear config contains MLP fields: {forbidden}")
    if checkpoint.get("encoder_state_dict") is not None:
        raise AssertionError("Aux linear checkpoint must not contain an encoder.")

    first, first_encoder = load_risk_checkpoint(
        str(checkpoint_path), torch.device("cpu"), "linear"
    )
    second, second_encoder = load_risk_checkpoint(
        str(checkpoint_path), torch.device("cpu"), "linear"
    )
    if first_encoder is not None or second_encoder is not None:
        raise AssertionError("Linear loader unexpectedly returned an encoder.")
    parameter_count = sum(parameter.numel() for parameter in first.parameters())
    if parameter_count != 4385:
        raise AssertionError(f"Aux linear parameter count is {parameter_count}, expected 4385.")

    generator = torch.Generator(device="cpu").manual_seed(20260801)
    features = torch.randn(16, 4096, generator=generator)
    rho_idx = torch.arange(8, dtype=torch.long).repeat_interleave(2)
    first_output = first(features, rho_idx)
    second_output = second(features, rho_idx)
    for key in ("raw_risk", "risk"):
        if not torch.equal(first_output[key], second_output[key]):
            raise AssertionError(f"Repeated linear load changed {key} values.")
        if not torch.isfinite(first_output[key]).all():
            raise AssertionError(f"Aux checkpoint produced non-finite {key} values.")
    first_thresholds = first.thresholds(rho_idx)
    second_thresholds = second.thresholds(rho_idx)
    if not torch.equal(first_thresholds, second_thresholds):
        raise AssertionError("Repeated linear load changed calibrated thresholds.")
    if first.risk_thresholds is None or first.risk_thresholds.numel() != 8:
        raise AssertionError("Aux checkpoint must store eight calibrated thresholds.")
    first_loss = first.control_loss(features, rho_idx)
    second_loss = second.control_loss(features, rho_idx)
    if not torch.equal(first_loss, second_loss):
        raise AssertionError("Repeated linear load changed control loss.")

    return {
        "schema_version": 1,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "model_family": checkpoint["model_family"],
        "model_name": checkpoint.get("model_name"),
        "epoch": int(checkpoint["epoch"]),
        "best_metric_name": checkpoint.get("best_metric_name"),
        "best_metric": float(checkpoint["best_metric"]),
        "parameter_count": parameter_count,
        "risk_thresholds": [float(value) for value in first.risk_thresholds.tolist()],
        "threshold_target_tpr": first.threshold_target_tpr,
        "raw_risk_sha256": _tensor_sha256(first_output["raw_risk"]),
        "risk_sha256": _tensor_sha256(first_output["risk"]),
        "control_loss": float(first_loss.item()),
        "status": "passed",
    }


def main() -> None:
    args = _parse_args()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    report = check_checkpoint(checkpoint_path)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Aux checkpoint acceptance passed: epoch={report['epoch']} "
        f"{report['best_metric_name']}={report['best_metric']:.6f}",
        flush=True,
    )
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
