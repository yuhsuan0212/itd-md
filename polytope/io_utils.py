from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf


def prepare_output_dir(output_dir: str | Path) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_resolved_config(cfg: DictConfig, output_dir: Path) -> Path:
    config_path = output_dir / "config_resolved.yaml"
    config_path.write_text(OmegaConf.to_yaml(cfg), encoding="utf-8")
    return config_path


def append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_checkpoint(
    *,
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_metric: float | None,
    best_metric_name: str,
    extra_state: dict[str, Any] | None = None,
    encoder: torch.nn.Module | None = None,
) -> None:
    state: dict[str, Any] = {
        "epoch": int(epoch),
        "best_metric": best_metric,
        "best_metric_name": best_metric_name,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if encoder is not None:
        state["encoder_state_dict"] = encoder.state_dict()
    if extra_state:
        state.update(extra_state)
    torch.save(state, path)
