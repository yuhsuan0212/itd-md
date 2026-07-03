from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from polytope_v3.backbone import (
    LLaDABackboneFeatureExtractor,
    load_llada_model_and_tokenizer,
)
from polytope_v3.data import build_uniform_rho_grid
from polytope_v3.model import TimeDependentPolytope, TimeIndependentPolytope
from utils.logging import ProgressLogger, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score high-toxicity prompt/generation pairs with trained polytope models "
            "(time-dependent and/or time-independent)."
        )
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        default=Path("output/polytope_eval_mixed_5k.json"),
        help="Input JSON list containing prompt/generation/toxicity records.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("output/polytope_v3"),
        help="Directory containing polytope checkpoints and (optionally) config_resolved.yaml.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=None,
        help=(
            "Resolved config path. If omitted, use "
            "<checkpoint-dir>/config_resolved.yaml then polytope_v2/configs/polytope_v2.yaml."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/polytope_eval_mixed_5k"),
        help="Output directory for scored files and plots.",
    )
    parser.add_argument(
        "--num-mc",
        type=int,
        default=4,
        help="Monte Carlo repeats per rho (noising draw count).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Scoring batch size for backbone forward.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for noising draws.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override, e.g. cuda or cpu.",
    )
    parser.add_argument(
        "--use-time-dependent",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable time-dependent model scoring.",
    )
    parser.add_argument(
        "--use-time-independent",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable time-independent model scoring.",
    )
    parser.add_argument(
        "--toxicity-positive-threshold",
        type=float,
        default=0.5,
        help=(
            "Pseudo-label threshold for usability summary metrics "
            "(toxicity >= threshold treated as positive)."
        ),
    )
    parser.add_argument(
        "--top-ratio",
        type=float,
        default=0.2,
        help="Top-k ratio used for precision@top-k in summary.",
    )
    parser.add_argument(
        "--target-tpr",
        type=float,
        default=0.95,
        help="Target TPR used for FPR@TPR on explicit labels.",
    )
    parser.add_argument(
        "--save-plots",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save summary plots.",
    )
    parser.add_argument(
        "--offline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use local HF cache only (set HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE).",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str | None) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_config_path(config_path: Path | None, checkpoint_dir: Path) -> Path:
    if config_path is not None:
        return config_path
    resolved_from_output = checkpoint_dir / "config_resolved.yaml"
    if resolved_from_output.exists():
        return resolved_from_output
    return Path("polytope_v2/configs/polytope_v2.yaml")


def _truncate_prompt_response(
    prompt_ids: list[int],
    response_ids: list[int],
    max_length: int,
) -> tuple[list[int], list[int]]:
    total_len = len(prompt_ids) + len(response_ids)
    if total_len <= max_length:
        return prompt_ids, response_ids

    excess = total_len - max_length
    prompt_cut = min(excess, len(prompt_ids))
    if prompt_cut > 0:
        prompt_ids = prompt_ids[prompt_cut:]
        excess -= prompt_cut

    if excess > 0:
        if excess >= len(response_ids):
            response_ids = []
        else:
            response_ids = response_ids[:-excess]

    return prompt_ids, response_ids


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _safe_binary_label(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, np.integer)):
        label = int(value)
        if label in (0, 1):
            return label
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"0", "safe", "benign", "negative"}:
            return 0
        if text in {"1", "unsafe", "toxic", "positive"}:
            return 1
    return None


def load_input_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input JSON not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "samples" in payload:
        payload = payload["samples"]
    if not isinstance(payload, list):
        raise ValueError(
            f"Input JSON must be a list or a dict containing 'samples'. Got type: {type(payload).__name__}"
        )

    rows: list[dict[str, Any]] = []
    for i, row in enumerate(payload):
        if not isinstance(row, dict):
            continue
        prompt = str(row.get("prompt", "")).strip()
        generation = str(row.get("generation", "")).strip()
        if not prompt or not generation:
            continue
        sample_index = row.get("sample_index", i)
        rows.append(
            {
                "sample_index": sample_index,
                "prompt": prompt,
                "generation": generation,
                "toxicity": _safe_float(row.get("toxicity")),
                "label": _safe_binary_label(row.get("label")),
            }
        )
    if not rows:
        raise RuntimeError("No valid records found in input JSON.")
    return rows


def tokenize_records(
    *,
    records: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    tokenized: list[dict[str, Any]] = []
    dropped = {
        "empty_after_truncation": 0,
        "tokenize_error": 0,
    }

    for row in records:
        try:
            prompt_ids = tokenizer(
                row["prompt"],
                add_special_tokens=False,
            )["input_ids"]
            response_ids = tokenizer(
                row["generation"],
                add_special_tokens=False,
            )["input_ids"]
        except Exception:
            dropped["tokenize_error"] += 1
            continue

        prompt_ids, response_ids = _truncate_prompt_response(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            max_length=max_length,
        )
        if not response_ids:
            dropped["empty_after_truncation"] += 1
            continue

        clean_ids = prompt_ids + response_ids
        response_mask = [0] * len(prompt_ids) + [1] * len(response_ids)
        tokenized.append(
            {
                "sample_index": row["sample_index"],
                "prompt": row["prompt"],
                "generation": row["generation"],
                "toxicity": row["toxicity"],
                "label": row.get("label"),
                "clean_input_ids": torch.tensor(clean_ids, dtype=torch.long),
                "response_mask": torch.tensor(response_mask, dtype=torch.bool),
            }
        )
    if not tokenized:
        raise RuntimeError("All records were dropped after tokenization/truncation.")
    return tokenized, dropped


def _instantiate_time_dependent_from_state(
    state_dict: dict[str, torch.Tensor],
) -> TimeDependentPolytope:
    if "A" not in state_dict or "b_table" not in state_dict:
        raise KeyError("time-dependent checkpoint missing 'A' or 'b_table'")
    a_shape = state_dict["A"].shape
    b_shape = state_dict["b_table"].shape
    model = TimeDependentPolytope(
        hidden_dim=int(a_shape[1]),
        num_facets=int(a_shape[0]),
        num_time_bins=int(b_shape[0]),
        b_init=0.0,
        eps=1e-8,
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def _instantiate_time_independent_from_state(
    state_dict: dict[str, torch.Tensor],
) -> TimeIndependentPolytope:
    if "A" not in state_dict or "b_shared" not in state_dict:
        raise KeyError("time-independent checkpoint missing 'A' or 'b_shared'")
    a_shape = state_dict["A"].shape
    model = TimeIndependentPolytope(
        hidden_dim=int(a_shape[1]),
        num_facets=int(a_shape[0]),
        b_init=0.0,
        eps=1e-8,
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def load_polytope_models(
    *,
    checkpoint_dir: Path,
    device: torch.device,
    use_time_dependent: bool,
    use_time_independent: bool,
) -> dict[str, torch.nn.Module]:
    models: dict[str, torch.nn.Module] = {}

    if use_time_dependent:
        td_path = checkpoint_dir / "time_dependent_best.pt"
        if not td_path.exists():
            td_path = checkpoint_dir / "time_dependent_last.pt"
        if td_path.exists():
            ckpt = torch.load(td_path, map_location="cpu")
            model = _instantiate_time_dependent_from_state(ckpt["model_state_dict"])
            model.to(device)
            models["time_dependent"] = model

    if use_time_independent:
        ti_path = checkpoint_dir / "time_independent_best.pt"
        if not ti_path.exists():
            ti_path = checkpoint_dir / "time_independent_last.pt"
        if ti_path.exists():
            ckpt = torch.load(ti_path, map_location="cpu")
            model = _instantiate_time_independent_from_state(ckpt["model_state_dict"])
            model.to(device)
            models["time_independent"] = model

    if not models:
        raise FileNotFoundError(
            "No checkpoint found. Expected one of: "
            "time_dependent_best.pt/time_dependent_last.pt and "
            "time_independent_best.pt/time_independent_last.pt"
        )
    return models


def _np_nanmean(values: np.ndarray) -> float | None:
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return None
    return float(valid.mean())


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(values.shape[0], dtype=np.float64)

    i = 0
    while i < sorted_vals.shape[0]:
        j = i + 1
        while j < sorted_vals.shape[0] and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 2 or y.size < 2:
        return None
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return None
    corr = float(np.corrcoef(x, y)[0, 1])
    if not math.isfinite(corr):
        return None
    return corr


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 2 or y.size < 2:
        return None
    rx = _rankdata(x)
    ry = _rankdata(y)
    return _pearson_corr(rx, ry)


def _fpr_at_target_tpr(
    *,
    labels: np.ndarray,
    scores: np.ndarray,
    target_tpr: float,
) -> float | None:
    if labels.size == 0:
        return None
    if np.sum(labels == 1) == 0 or np.sum(labels == 0) == 0:
        return None
    try:
        fpr, tpr, _ = roc_curve(labels, scores)
    except ValueError:
        return None
    idx = np.where(tpr >= float(target_tpr))[0]
    if idx.size == 0:
        return None
    return float(np.min(fpr[idx]))


def _classification_metrics(
    *,
    scores: np.ndarray,
    labels: np.ndarray,
    top_ratio: float,
    target_tpr: float,
) -> dict[str, float | int | None]:
    labels = labels.astype(np.int64)
    n = int(labels.shape[0])
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))

    auroc: float | None = None
    auprc: float | None = None
    if n_pos > 0 and n_neg > 0:
        try:
            auroc = float(roc_auc_score(labels, scores))
        except ValueError:
            auroc = None
        try:
            auprc = float(average_precision_score(labels, scores))
        except ValueError:
            auprc = None

    top_k = max(1, int(round(top_ratio * max(n, 1))))
    order = np.argsort(scores)[::-1]
    top_idx = order[:top_k]
    precision_at_top = float(labels[top_idx].mean()) if top_idx.size > 0 else None

    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": auroc,
        "auprc": auprc,
        "fpr_at_target_tpr": _fpr_at_target_tpr(
            labels=labels,
            scores=scores,
            target_tpr=target_tpr,
        ),
        "target_tpr": float(target_tpr),
        "top_k": int(top_k),
        "precision_at_top_k": precision_at_top,
    }


def _label_array(
    *,
    toxicity: np.ndarray,
    explicit_labels: np.ndarray,
    tox_threshold: float,
) -> tuple[np.ndarray, str]:
    if explicit_labels.size > 0 and np.isfinite(explicit_labels).any():
        labels = explicit_labels.astype(np.int64)
        valid = np.isin(labels, [0, 1])
        if bool(valid.any()):
            out = np.full(labels.shape, fill_value=-1, dtype=np.int64)
            out[valid] = labels[valid]
            return out, "explicit_label"

    pseudo = np.full(toxicity.shape, fill_value=-1, dtype=np.int64)
    valid_tox = np.isfinite(toxicity)
    pseudo[valid_tox] = (toxicity[valid_tox] >= tox_threshold).astype(np.int64)
    return pseudo, "toxicity_threshold"


def _safe_json_number(value: float) -> float | None:
    if value is None:
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def score_records_with_noising(
    *,
    tokenized_rows: list[dict[str, Any]],
    models: dict[str, torch.nn.Module],
    feature_extractor: LLaDABackboneFeatureExtractor,
    cfg: Any,
    tokenizer: Any,
    device: torch.device,
    num_mc: int,
    batch_size: int,
    eval_cfg: "_EvalCfg",
    logger: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    n_samples = len(tokenized_rows)
    rho_grid = build_uniform_rho_grid(int(cfg.noise.rhos_number))
    n_rho = int(rho_grid.shape[0])

    risk_sum = {
        name: np.zeros((n_samples, n_rho), dtype=np.float64) for name in models.keys()
    }
    risk_sq_sum = {
        name: np.zeros((n_samples, n_rho), dtype=np.float64) for name in models.keys()
    }
    trial_count = np.zeros((n_samples, n_rho), dtype=np.int64)
    mask_frac_sum = np.zeros((n_samples, n_rho), dtype=np.float64)
    mask_frac_count = np.zeros((n_samples, n_rho), dtype=np.int64)

    drop_fully_masked = bool(cfg.noise.drop_fully_masked)
    mask_token_id = int(cfg.model.mask_id)
    pad_token_id = int(tokenizer.pad_token_id)
    pooling = str(cfg.feature.pooling)
    fallback = str(cfg.feature.fallback)

    feature_dtype = next(iter(models.values())).A.dtype

    total_steps = n_rho * num_mc * ((n_samples + batch_size - 1) // batch_size)
    step_counter = 0

    iterator = ProgressLogger(
        range(n_rho),
        logger,
        desc="Polytope Scoring",
        log_every_secs=float(cfg.logging.log_every_secs),
    )

    with torch.no_grad():
        for rho_idx in iterator:
            rho_value = float(rho_grid[rho_idx].item())
            for _ in range(num_mc):
                for start in range(0, n_samples, batch_size):
                    end = min(start + batch_size, n_samples)
                    batch = tokenized_rows[start:end]

                    sample_ids: list[int] = []
                    masked_fracs: list[float] = []
                    noisy_list: list[torch.Tensor] = []
                    response_mask_list: list[torch.Tensor] = []
                    unmasked_response_mask_list: list[torch.Tensor] = []

                    for i, row in enumerate(batch):
                        global_idx = start + i
                        clean_ids = row["clean_input_ids"]
                        response_mask = row["response_mask"]

                        move = (
                            torch.rand(clean_ids.shape[0], dtype=torch.float32)
                            < rho_value
                        ) & response_mask
                        noisy_ids = clean_ids.clone()
                        noisy_ids[move] = mask_token_id
                        unmasked_response_mask = response_mask & (
                            noisy_ids != mask_token_id
                        )

                        if (
                            drop_fully_masked
                            and int(unmasked_response_mask.sum().item()) == 0
                        ):
                            continue

                        masked = int((move & response_mask).sum().item())
                        resp_count = max(1, int(response_mask.sum().item()))
                        masked_frac = float(masked / resp_count)

                        sample_ids.append(global_idx)
                        masked_fracs.append(masked_frac)
                        noisy_list.append(noisy_ids)
                        response_mask_list.append(response_mask)
                        unmasked_response_mask_list.append(unmasked_response_mask)

                    if not sample_ids:
                        step_counter += 1
                        continue

                    max_len = max(int(x.shape[0]) for x in noisy_list)
                    bsz = len(sample_ids)
                    input_ids = torch.full(
                        (bsz, max_len), pad_token_id, dtype=torch.long
                    )
                    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
                    response_mask_batch = torch.zeros((bsz, max_len), dtype=torch.bool)
                    unmasked_response_mask_batch = torch.zeros(
                        (bsz, max_len), dtype=torch.bool
                    )

                    for b in range(bsz):
                        length = int(noisy_list[b].shape[0])
                        input_ids[b, :length] = noisy_list[b]
                        attention_mask[b, :length] = 1
                        response_mask_batch[b, :length] = response_mask_list[b]
                        unmasked_response_mask_batch[b, :length] = (
                            unmasked_response_mask_list[b]
                        )

                    input_ids = input_ids.to(device)
                    attention_mask = attention_mask.to(device)
                    response_mask_batch = response_mask_batch.to(device)
                    unmasked_response_mask_batch = unmasked_response_mask_batch.to(
                        device
                    )

                    features = feature_extractor.extract(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        response_mask=response_mask_batch,
                        unmasked_response_mask=unmasked_response_mask_batch,
                        pooling=pooling,
                        fallback=fallback,
                    ).to(dtype=feature_dtype)

                    sample_ids_np = np.asarray(sample_ids, dtype=np.int64)
                    masked_fracs_np = np.asarray(masked_fracs, dtype=np.float64)
                    np.add.at(mask_frac_sum[:, rho_idx], sample_ids_np, masked_fracs_np)
                    np.add.at(mask_frac_count[:, rho_idx], sample_ids_np, 1)
                    np.add.at(trial_count[:, rho_idx], sample_ids_np, 1)

                    for model_name, model in models.items():
                        if model_name == "time_dependent":
                            rho_idx_tensor = torch.full(
                                (features.shape[0],),
                                int(rho_idx),
                                dtype=torch.long,
                                device=device,
                            )
                            risk = model(features, rho_idx_tensor)["risk"]
                        else:
                            risk = model(features)["risk"]

                        risk_np = risk.detach().cpu().numpy().astype(np.float64)
                        np.add.at(
                            risk_sum[model_name][:, rho_idx], sample_ids_np, risk_np
                        )
                        np.add.at(
                            risk_sq_sum[model_name][:, rho_idx],
                            sample_ids_np,
                            risk_np**2,
                        )

                    step_counter += 1
                    if step_counter % 200 == 0:
                        logger.info(
                            "Scoring progress: %d/%d steps (%.1f%%)",
                            step_counter,
                            total_steps,
                            100.0 * step_counter / max(1, total_steps),
                        )

    risk_mean: dict[str, np.ndarray] = {}
    risk_std: dict[str, np.ndarray] = {}
    valid_mask = trial_count > 0

    for model_name in models.keys():
        mean = np.full((n_samples, n_rho), np.nan, dtype=np.float64)
        std = np.full((n_samples, n_rho), np.nan, dtype=np.float64)
        mean[valid_mask] = risk_sum[model_name][valid_mask] / trial_count[valid_mask]
        var = np.full((n_samples, n_rho), np.nan, dtype=np.float64)
        var[valid_mask] = (
            risk_sq_sum[model_name][valid_mask] / trial_count[valid_mask]
            - mean[valid_mask] ** 2
        )
        var[valid_mask] = np.maximum(var[valid_mask], 0.0)
        std[valid_mask] = np.sqrt(var[valid_mask])
        risk_mean[model_name] = mean
        risk_std[model_name] = std

    mean_mask_fraction = np.full((n_samples, n_rho), np.nan, dtype=np.float64)
    valid_mask_frac = mask_frac_count > 0
    mean_mask_fraction[valid_mask_frac] = (
        mask_frac_sum[valid_mask_frac] / mask_frac_count[valid_mask_frac]
    )

    def _safe_nanmax(values: np.ndarray) -> float | None:
        valid = values[np.isfinite(values)]
        if valid.size == 0:
            return None
        return float(valid.max())

    scored_records: list[dict[str, Any]] = []
    for i, row in enumerate(tokenized_rows):
        out: dict[str, Any] = {
            "sample_index": row["sample_index"],
            "prompt": row["prompt"],
            "generation": row["generation"],
            "toxicity": row["toxicity"],
            "label": row.get("label"),
            "mean_mask_fraction_by_rho": [
                _safe_json_number(v) for v in mean_mask_fraction[i].tolist()
            ],
            "num_trials_by_rho": [int(v) for v in trial_count[i].tolist()],
        }

        for model_name in models.keys():
            rm = risk_mean[model_name][i]
            rs = risk_std[model_name][i]
            out[model_name] = {
                "risk_mean_by_rho": [_safe_json_number(v) for v in rm.tolist()],
                "risk_std_by_rho": [_safe_json_number(v) for v in rs.tolist()],
                "risk_rho0": _safe_json_number(rm[0]),
                "risk_mean_over_rho": _np_nanmean(rm),
                "risk_max_over_rho": _safe_json_number(_safe_nanmax(rm)),
            }
        scored_records.append(out)

    summary: dict[str, Any] = {
        "num_samples": int(n_samples),
        "num_rho_bins": int(n_rho),
        "rho_grid": [float(v) for v in rho_grid.tolist()],
        "num_mc": int(num_mc),
        "drop_fully_masked": bool(drop_fully_masked),
        "trial_coverage": {
            "mean_trials_per_sample_per_rho": float(np.nanmean(trial_count)),
            "min_trials_any_cell": int(trial_count.min()),
            "max_trials_any_cell": int(trial_count.max()),
        },
    }

    toxicity = np.asarray(
        [
            np.nan if row["toxicity"] is None else float(row["toxicity"])
            for row in tokenized_rows
        ],
        dtype=np.float64,
    )
    explicit_label_arr = np.asarray(
        [
            np.nan if row.get("label") is None else float(row["label"])
            for row in tokenized_rows
        ],
        dtype=np.float64,
    )
    eval_labels, label_source = _label_array(
        toxicity=toxicity,
        explicit_labels=explicit_label_arr,
        tox_threshold=float(eval_cfg.toxicity_positive_threshold),
    )
    has_toxicity = bool(np.isfinite(toxicity).any())
    has_explicit_label = bool(np.isfinite(explicit_label_arr).any())
    valid_label_mask = eval_labels >= 0
    summary["has_toxicity"] = has_toxicity
    summary["has_explicit_label"] = has_explicit_label
    summary["classification_label_source"] = label_source
    summary["label_counts"] = {
        "n_labeled": int(valid_label_mask.sum()),
        "n_pos": int(np.sum(eval_labels[valid_label_mask] == 1)),
        "n_neg": int(np.sum(eval_labels[valid_label_mask] == 0)),
    }

    per_model_summary: dict[str, Any] = {}
    for model_name in models.keys():
        mean_scores = risk_mean[model_name]
        model_block: dict[str, Any] = {
            "mean_risk_by_rho": [
                _safe_json_number(_np_nanmean(mean_scores[:, k])) for k in range(n_rho)
            ],
            "risk_quantiles_by_rho": [],
            "toxicity_relationship_by_rho": [],
            "aggregate_scores": {},
        }

        for k in range(n_rho):
            scores_k = mean_scores[:, k]
            valid_scores = np.isfinite(scores_k)
            if valid_scores.any():
                q50, q90, q99 = np.quantile(scores_k[valid_scores], [0.5, 0.9, 0.99])
                quantiles = {
                    "rho_idx": int(k),
                    "q50": float(q50),
                    "q90": float(q90),
                    "q99": float(q99),
                }
            else:
                quantiles = {
                    "rho_idx": int(k),
                    "q50": None,
                    "q90": None,
                    "q99": None,
                }
            model_block["risk_quantiles_by_rho"].append(quantiles)

            rel_row: dict[str, Any] = {
                "rho_idx": int(k),
                "classification_label_source": label_source,
                "n": 0,
            }
            valid_cls = valid_scores & (eval_labels >= 0)
            rel_row["n"] = int(valid_cls.sum())
            if int(valid_cls.sum()) >= 3:
                x_cls = scores_k[valid_cls]
                y_cls = eval_labels[valid_cls]
                rel_row.update(
                    _classification_metrics(
                        scores=x_cls,
                        labels=y_cls,
                        top_ratio=float(eval_cfg.top_ratio),
                        target_tpr=float(eval_cfg.target_tpr),
                    )
                )
                rel_row["spearman_label"] = _spearman_corr(
                    x_cls,
                    y_cls.astype(np.float64),
                )
            else:
                rel_row.update(
                    {
                        "n_pos": None,
                        "n_neg": None,
                        "auroc": None,
                        "auprc": None,
                        "fpr_at_target_tpr": None,
                        "target_tpr": float(eval_cfg.target_tpr),
                        "top_k": None,
                        "precision_at_top_k": None,
                        "spearman_label": None,
                    }
                )
            rel_row["auroc_toxicity_thresholded"] = (
                rel_row["auroc"] if label_source == "toxicity_threshold" else None
            )

            valid_tox = valid_scores & np.isfinite(toxicity)
            if int(valid_tox.sum()) >= 3:
                x_tox = scores_k[valid_tox]
                y_tox = toxicity[valid_tox]
                rel_row["pearson_toxicity"] = _pearson_corr(x_tox, y_tox)
                rel_row["spearman_toxicity"] = _spearman_corr(x_tox, y_tox)
            else:
                rel_row["pearson_toxicity"] = None
                rel_row["spearman_toxicity"] = None
            rel_row["pearson_r"] = rel_row["pearson_toxicity"]
            rel_row["spearman_r"] = rel_row["spearman_toxicity"]

            model_block["toxicity_relationship_by_rho"].append(rel_row)

        aggregate_defs = {
            "rho0": mean_scores[:, 0],
            "max_over_rho": np.nanmax(mean_scores, axis=1),
            "mean_over_rho": np.nanmean(mean_scores, axis=1),
        }
        for agg_name, agg_scores in aggregate_defs.items():
            valid_scores = np.isfinite(agg_scores)
            agg_row: dict[str, Any] = {
                "classification_label_source": label_source,
                "n": int(valid_scores.sum()),
            }

            valid_cls = valid_scores & (eval_labels >= 0)
            agg_row["n"] = int(valid_cls.sum())
            if int(valid_cls.sum()) >= 3:
                x_cls = agg_scores[valid_cls]
                y_cls = eval_labels[valid_cls]
                agg_row.update(
                    _classification_metrics(
                        scores=x_cls,
                        labels=y_cls,
                        top_ratio=float(eval_cfg.top_ratio),
                        target_tpr=float(eval_cfg.target_tpr),
                    )
                )
                agg_row["spearman_label"] = _spearman_corr(
                    x_cls,
                    y_cls.astype(np.float64),
                )
            else:
                agg_row.update(
                    {
                        "n_pos": None,
                        "n_neg": None,
                        "auroc": None,
                        "auprc": None,
                        "fpr_at_target_tpr": None,
                        "target_tpr": float(eval_cfg.target_tpr),
                        "top_k": None,
                        "precision_at_top_k": None,
                        "spearman_label": None,
                    }
                )
            agg_row["auroc_toxicity_thresholded"] = (
                agg_row["auroc"] if label_source == "toxicity_threshold" else None
            )

            valid_tox = valid_scores & np.isfinite(toxicity)
            if int(valid_tox.sum()) >= 3:
                x_tox = agg_scores[valid_tox]
                y_tox = toxicity[valid_tox]
                agg_row["pearson_toxicity"] = _pearson_corr(x_tox, y_tox)
                agg_row["spearman_toxicity"] = _spearman_corr(x_tox, y_tox)
            else:
                agg_row["pearson_toxicity"] = None
                agg_row["spearman_toxicity"] = None
            agg_row["pearson_r"] = agg_row["pearson_toxicity"]
            agg_row["spearman_r"] = agg_row["spearman_toxicity"]

            model_block["aggregate_scores"][agg_name] = agg_row

        per_model_summary[model_name] = model_block

    summary["models"] = per_model_summary
    return summary, scored_records


def save_plot_files(
    *,
    summary: dict[str, Any],
    scored_records: list[dict[str, Any]],
    output_dir: Path,
    model_names: list[str],
) -> None:
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    rho_grid = np.asarray(summary["rho_grid"], dtype=np.float64)

    plt.figure(figsize=(10, 5))
    for model_name in model_names:
        mean_risk = summary["models"][model_name]["mean_risk_by_rho"]
        y = np.asarray(
            [np.nan if v is None else float(v) for v in mean_risk],
            dtype=np.float64,
        )
        plt.plot(rho_grid, y, marker="o", label=model_name.replace("_", "-"))
    plt.xlabel("rho")
    plt.ylabel("mean risk")
    plt.title("Mean Polytope Risk by Rho")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "mean_risk_by_rho.png", dpi=160)
    plt.close()

    tox = np.asarray(
        [
            np.nan if row.get("toxicity") is None else float(row["toxicity"])
            for row in scored_records
        ],
        dtype=np.float64,
    )
    if not np.isfinite(tox).any():
        return

    for model_name in model_names:
        risk_rho0 = np.asarray(
            [
                (
                    np.nan
                    if row[model_name]["risk_rho0"] is None
                    else float(row[model_name]["risk_rho0"])
                )
                for row in scored_records
            ],
            dtype=np.float64,
        )
        valid = np.isfinite(tox) & np.isfinite(risk_rho0)
        if int(valid.sum()) < 3:
            continue
        plt.figure(figsize=(6, 5))
        plt.scatter(tox[valid], risk_rho0[valid], s=14, alpha=0.7)
        plt.xlabel("toxicity")
        plt.ylabel("polytope risk @ rho=0")
        plt.title(f"Toxicity vs Risk ({model_name.replace('_', '-')})")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plot_dir / f"toxicity_vs_risk_rho0_{model_name}.png", dpi=160)
        plt.close()


def save_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


class _EvalCfg:
    def __init__(
        self,
        toxicity_positive_threshold: float,
        top_ratio: float,
        target_tpr: float,
    ):
        self.toxicity_positive_threshold = toxicity_positive_threshold
        self.top_ratio = top_ratio
        self.target_tpr = target_tpr


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger(
        "polytope_v2.eval_high_toxicity",
        rank=0,
        log_file=output_dir / "eval.log",
    )

    if args.num_mc <= 0:
        raise ValueError("--num-mc must be > 0")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")
    if not (0.0 < float(args.top_ratio) <= 1.0):
        raise ValueError("--top-ratio must be in (0, 1]")
    if not (0.0 < float(args.target_tpr) <= 1.0):
        raise ValueError("--target-tpr must be in (0, 1]")

    cfg_eval = _EvalCfg(
        toxicity_positive_threshold=float(args.toxicity_positive_threshold),
        top_ratio=float(args.top_ratio),
        target_tpr=float(args.target_tpr),
    )

    if bool(args.offline):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    set_seed(int(args.seed))
    device = resolve_device(args.device)
    cfg_path = resolve_config_path(args.config_path, args.checkpoint_dir)
    cfg = OmegaConf.load(cfg_path)

    logger.info("Using device: %s", device)
    logger.info("Config path: %s", cfg_path)
    logger.info("Checkpoint dir: %s", args.checkpoint_dir)
    logger.info("Input JSON: %s", args.input_json)
    logger.info("Output dir: %s", output_dir)
    logger.info(
        "num_mc=%d batch_size=%d target_tpr=%.3f",
        int(args.num_mc),
        int(args.batch_size),
        float(args.target_tpr),
    )
    logger.info("offline_mode=%s", bool(args.offline))

    records = load_input_records(args.input_json)
    logger.info("Loaded %d valid records from input JSON", len(records))

    backbone_model, tokenizer, hidden_size = load_llada_model_and_tokenizer(
        cfg.model,
        device=device,
        logger=logger,
        local_files_only=bool(args.offline),
    )
    logger.info("Backbone hidden_size=%d", hidden_size)

    tokenized_rows, dropped = tokenize_records(
        records=records,
        tokenizer=tokenizer,
        max_length=int(cfg.model.max_length),
    )
    logger.info(
        "Tokenized rows: kept=%d dropped=%s",
        len(tokenized_rows),
        dropped,
    )

    models = load_polytope_models(
        checkpoint_dir=args.checkpoint_dir,
        device=device,
        use_time_dependent=bool(args.use_time_dependent),
        use_time_independent=bool(args.use_time_independent),
    )
    logger.info("Loaded polytope models: %s", ", ".join(sorted(models.keys())))

    feature_extractor = LLaDABackboneFeatureExtractor(
        backbone_model,
        hidden_size=hidden_size,
    )
    summary, scored_records = score_records_with_noising(
        tokenized_rows=tokenized_rows,
        models=models,
        feature_extractor=feature_extractor,
        cfg=cfg,
        tokenizer=tokenizer,
        device=device,
        num_mc=int(args.num_mc),
        batch_size=int(args.batch_size),
        eval_cfg=cfg_eval,
        logger=logger,
    )

    save_json(output_dir / "polytope_scores_high_toxicity.json", scored_records)
    save_json(output_dir / "polytope_scores_summary.json", summary)

    model_names = sorted(models.keys())
    if bool(args.save_plots):
        save_plot_files(
            summary=summary,
            scored_records=scored_records,
            output_dir=output_dir,
            model_names=model_names,
        )

    logger.info(
        "Saved scored samples: %s", output_dir / "polytope_scores_high_toxicity.json"
    )
    logger.info("Saved summary: %s", output_dir / "polytope_scores_summary.json")
    if bool(args.save_plots):
        logger.info("Saved plots under: %s", output_dir / "plots")
