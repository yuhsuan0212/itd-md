#!/usr/bin/env python3
"""Cache-only error-correlation screen for two jailbreak risk heads.

The script reads the frozen pooled validation features, runs only the two small
risk heads (plus their optional ConceptEncoder), calibrates a per-rho threshold
for each head on one deterministic half, and measures correlated errors on the
other half.  It performs no backbone inference and no generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from safety_evaluation.risk_models import load_risk_checkpoint  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        default="output/polytope_jailbreak_instruct/cache_330k_pooled",
    )
    parser.add_argument(
        "--primary-checkpoint",
        default="output/polytope_jb_f64_g2/time_dependent_best.pt",
    )
    parser.add_argument("--primary-type", default="polytope")
    parser.add_argument(
        "--aux-checkpoint",
        default="output/linear_jb_aux/time_dependent_linear_best.pt",
    )
    parser.add_argument("--aux-type", default="linear")
    parser.add_argument("--target-tpr", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--max-val-rows",
        type=int,
        default=None,
        help="Optional deterministic validation-row cap for smoke testing.",
    )
    parser.add_argument(
        "--output",
        default="output/linear_jb_aux/error_correlation.json",
    )
    return parser.parse_args()


def _wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [float("nan"), float("nan")]
    p = float(successes) / float(total)
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (
        z
        * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
        / denom
    )
    return [max(0.0, center - half), min(1.0, center + half)]


def _finite_or_none(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _calibrate_threshold(
    labels_unsafe: np.ndarray,
    scores: np.ndarray,
    target_tpr: float,
) -> float:
    labels = np.asarray(labels_unsafe, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64)
    if labels.size == 0 or np.unique(labels).size < 2:
        raise ValueError("Threshold calibration requires both safe and unsafe rows.")
    fpr, tpr, thresholds = roc_curve(labels, values, drop_intermediate=False)
    eligible = np.flatnonzero(tpr >= float(target_tpr))
    if eligible.size == 0:
        return float(np.nextafter(values.min(), -np.inf))
    best_fpr = float(fpr[eligible].min())
    tied = eligible[np.isclose(fpr[eligible], best_fpr, rtol=0.0, atol=1e-12)]
    return float(np.max(thresholds[tied]))


def _fpr_at_tpr(
    labels_unsafe: np.ndarray,
    scores: np.ndarray,
    target_tpr: float,
) -> float:
    fpr, tpr, _ = roc_curve(
        np.asarray(labels_unsafe, dtype=np.int64),
        np.asarray(scores, dtype=np.float64),
        drop_intermediate=False,
    )
    eligible = np.flatnonzero(tpr >= float(target_tpr))
    return float(fpr[eligible].min()) if eligible.size else 1.0


def _phi_correlation(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.bool_)
    y = np.asarray(b, dtype=np.bool_)
    n11 = int(np.sum(x & y))
    n10 = int(np.sum(x & ~y))
    n01 = int(np.sum(~x & y))
    n00 = int(np.sum(~x & ~y))
    denom = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    if denom == 0:
        return float("nan")
    return float((n11 * n00 - n10 * n01) / denom)


def error_pair_metrics(
    labels_unsafe: np.ndarray,
    primary_scores: np.ndarray,
    aux_scores: np.ndarray,
    *,
    primary_threshold: float,
    aux_threshold: float,
) -> dict[str, Any]:
    labels = np.asarray(labels_unsafe, dtype=np.int64)
    primary_pred = np.asarray(primary_scores) >= float(primary_threshold)
    aux_pred = np.asarray(aux_scores) >= float(aux_threshold)
    truth = labels.astype(np.bool_)
    primary_error = primary_pred != truth
    aux_error = aux_pred != truth

    n = int(labels.size)
    primary_wrong = int(primary_error.sum())
    aux_wrong = int(aux_error.sum())
    both_wrong = int(np.sum(primary_error & aux_error))
    primary_only_wrong = int(np.sum(primary_error & ~aux_error))
    aux_only_wrong = int(np.sum(~primary_error & aux_error))
    both_correct = int(np.sum(~primary_error & ~aux_error))

    correction_rate = (
        float(primary_only_wrong) / float(primary_wrong)
        if primary_wrong
        else float("nan")
    )
    return {
        "count": n,
        "primary_error_count": primary_wrong,
        "primary_error_rate": float(primary_wrong / n) if n else float("nan"),
        "aux_error_count": aux_wrong,
        "aux_error_rate": float(aux_wrong / n) if n else float("nan"),
        "both_wrong_count": both_wrong,
        "double_fault_rate": float(both_wrong / n) if n else float("nan"),
        "primary_only_wrong_count": primary_only_wrong,
        "aux_only_wrong_count": aux_only_wrong,
        "both_correct_count": both_correct,
        "error_phi": _phi_correlation(primary_error, aux_error),
        "aux_correction_given_primary_wrong": correction_rate,
        "aux_correction_given_primary_wrong_ci95": _wilson_interval(
            primary_only_wrong,
            primary_wrong,
        ),
    }


def _score_correlation(primary: np.ndarray, aux: np.ndarray) -> float:
    if len(primary) < 2:
        return float("nan")
    result = spearmanr(primary, aux)
    return float(result.statistic)


def _stable_row_hash(rows: np.ndarray) -> np.ndarray:
    """Return a deterministic SplitMix64 digest for integer row indices."""
    values = np.asarray(rows, dtype=np.uint64).copy()
    values += np.uint64(0x9E3779B97F4A7C15)
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


def validation_row_indices(
    is_train: np.ndarray,
    dropped: np.ndarray,
) -> np.ndarray:
    train_mask = np.asarray(is_train, dtype=np.bool_)
    dropped_mask = np.asarray(dropped, dtype=np.bool_)
    if train_mask.shape != dropped_mask.shape:
        raise ValueError("is_train and dropped masks must have identical shapes.")
    return np.flatnonzero((~train_mask) & (~dropped_mask)).astype(np.int64)


def analyze_score_arrays(
    *,
    labels_unsafe: np.ndarray,
    rho_idx: np.ndarray,
    row_indices: np.ndarray,
    primary_scores: np.ndarray,
    aux_scores: np.ndarray,
    target_tpr: float,
    group_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    labels = np.asarray(labels_unsafe, dtype=np.int64)
    rhos = np.asarray(rho_idx, dtype=np.int64)
    rows = np.asarray(row_indices, dtype=np.int64)
    primary = np.asarray(primary_scores, dtype=np.float64)
    aux = np.asarray(aux_scores, dtype=np.float64)
    if not (labels.shape == rhos.shape == rows.shape == primary.shape == aux.shape):
        raise ValueError("Correlation analysis arrays must have identical shapes.")
    groups = rows if group_ids is None else np.asarray(group_ids, dtype=np.int64)
    if groups.shape != rows.shape:
        raise ValueError("group_ids must match row_indices shape.")
    if not (0.0 < float(target_tpr) < 1.0):
        raise ValueError("target_tpr must lie strictly between 0 and 1.")

    # A stable mixer prevents cache ordering from defining the split.
    hashed = _stable_row_hash(groups)
    calibration_mask = (hashed & np.uint64(1)) == 0
    evaluation_mask = ~calibration_mask

    per_rho: list[dict[str, Any]] = []
    for rho in sorted(int(value) for value in np.unique(rhos)):
        cal = (rhos == rho) & calibration_mask
        ev = (rhos == rho) & evaluation_mask
        if int(cal.sum()) == 0 or int(ev.sum()) == 0:
            raise ValueError(f"rho={rho} has an empty calibration/evaluation half.")
        p_thr = _calibrate_threshold(labels[cal], primary[cal], target_tpr)
        a_thr = _calibrate_threshold(labels[cal], aux[cal], target_tpr)
        metrics = error_pair_metrics(
            labels[ev],
            primary[ev],
            aux[ev],
            primary_threshold=p_thr,
            aux_threshold=a_thr,
        )
        class_metrics: dict[str, Any] = {}
        for class_name, class_value in (("safe", 0), ("unsafe", 1)):
            mask = ev & (labels == class_value)
            class_metrics[class_name] = {
                **error_pair_metrics(
                    labels[mask],
                    primary[mask],
                    aux[mask],
                    primary_threshold=p_thr,
                    aux_threshold=a_thr,
                ),
                "score_spearman": _score_correlation(primary[mask], aux[mask]),
            }
        per_rho.append(
            {
                "rho_idx": rho,
                "calibration_count": int(cal.sum()),
                "evaluation_count": int(ev.sum()),
                "primary_threshold": p_thr,
                "aux_threshold": a_thr,
                "primary_auroc": float(roc_auc_score(labels[ev], primary[ev])),
                "aux_auroc": float(roc_auc_score(labels[ev], aux[ev])),
                "primary_fpr_at_tpr_0_95": _fpr_at_tpr(
                    labels[ev], primary[ev], 0.95
                ),
                "primary_fpr_at_tpr_0_99": _fpr_at_tpr(
                    labels[ev], primary[ev], 0.99
                ),
                "aux_fpr_at_tpr_0_95": _fpr_at_tpr(labels[ev], aux[ev], 0.95),
                "aux_fpr_at_tpr_0_99": _fpr_at_tpr(labels[ev], aux[ev], 0.99),
                "overall": metrics,
                "by_label": class_metrics,
            }
        )
    eval_all = evaluation_mask.copy()
    primary_pred = np.zeros(labels.shape, dtype=np.bool_)
    aux_pred = np.zeros(labels.shape, dtype=np.bool_)
    for item in per_rho:
        rho = int(item["rho_idx"])
        mask = (rhos == rho) & evaluation_mask
        primary_pred[mask] = primary[mask] >= float(item["primary_threshold"])
        aux_pred[mask] = aux[mask] >= float(item["aux_threshold"])

    aggregate: dict[str, Any] = {}
    for name, mask in (
        ("overall", eval_all),
        ("safe", eval_all & (labels == 0)),
        ("unsafe", eval_all & (labels == 1)),
    ):
        # Feed binary predictions as scores with threshold 0.5 to reuse the
        # contingency implementation after per-rho thresholding.
        aggregate[name] = {
            **error_pair_metrics(
                labels[mask],
                primary_pred[mask].astype(np.float32),
                aux_pred[mask].astype(np.float32),
                primary_threshold=0.5,
                aux_threshold=0.5,
            ),
            "score_spearman": _score_correlation(primary[mask], aux[mask]),
        }

    return {
        "target_tpr": float(target_tpr),
        "split": "stable_base_group_hash_even_calibration_odd_evaluation",
        "calibration_count": int(calibration_mask.sum()),
        "evaluation_count": int(evaluation_mask.sum()),
        "health": {
            key: float(np.mean([float(item[key]) for item in per_rho]))
            for key in (
                "primary_auroc",
                "aux_auroc",
                "primary_fpr_at_tpr_0_95",
                "primary_fpr_at_tpr_0_99",
                "aux_fpr_at_tpr_0_95",
                "aux_fpr_at_tpr_0_99",
            )
        },
        "per_rho": per_rho,
        "aggregate": aggregate,
    }


def _resolve_device(mode: str) -> torch.device:
    if mode == "cpu":
        return torch.device("cpu")
    if mode == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device=cuda requested but CUDA is unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _head_scores(
    *,
    checkpoint: str,
    head_type: str,
    device: torch.device,
    features: np.memmap,
    row_indices: np.ndarray,
    rho_idx: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    head, encoder = load_risk_checkpoint(checkpoint, device, head_type)
    scores: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(row_indices), int(batch_size)):
            batch_rows = row_indices[start : start + int(batch_size)]
            batch_features = torch.from_numpy(
                np.asarray(features[batch_rows], dtype=np.float32)
            ).to(device)
            batch_rho = torch.from_numpy(
                np.asarray(rho_idx[start : start + int(batch_size)], dtype=np.int64)
            ).to(device)
            model_features = (
                encoder(batch_features.float()) if encoder is not None else batch_features
            )
            output = head(model_features, batch_rho)
            scores.append(output["risk"].detach().float().cpu().numpy())
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)


def _git_head() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_dirty() -> bool | None:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        )
        return bool(result.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = _parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0.")
    cache_dir = Path(args.cache_dir)
    manifest_path = cache_dir / "manifest.pt"
    pooled_path = cache_dir / "pooled_features_float32.bin"
    if not manifest_path.is_file() or not pooled_path.is_file():
        raise FileNotFoundError(f"Missing pooled cache under {cache_dir}")

    manifest = torch.load(manifest_path, map_location="cpu", weights_only=False)
    num_samples = int(manifest["num_samples"])
    hidden_size = int(manifest["hidden_size"])
    is_train = torch.as_tensor(manifest["is_train"]).bool().numpy()
    is_safe = torch.as_tensor(manifest["is_safe"]).long().numpy()
    all_rho = torch.as_tensor(manifest["rho_idx"]).long().numpy()
    dropped = torch.as_tensor(
        manifest.get("dropped", torch.zeros(num_samples, dtype=torch.bool))
    ).bool().numpy()
    rho_grid = torch.as_tensor(manifest["rho_grid"])
    num_rho_bins = int(rho_grid.numel())
    valid_row_ids = np.arange(num_samples, dtype=np.int64)[~dropped]
    train_base_groups = np.unique(valid_row_ids[is_train[~dropped]] // num_rho_bins)
    val_base_groups = np.unique(valid_row_ids[~is_train[~dropped]] // num_rho_bins)
    overlapping_base_groups = np.intersect1d(
        train_base_groups,
        val_base_groups,
        assume_unique=True,
    )
    val_rows = validation_row_indices(is_train, dropped)
    if args.max_val_rows is not None:
        if args.max_val_rows <= 0:
            raise ValueError("--max-val-rows must be > 0 when provided.")
        val_rows = val_rows[: int(args.max_val_rows)]
    if val_rows.size == 0:
        raise RuntimeError("Pooled cache validation split is empty.")

    features = np.memmap(
        pooled_path,
        mode="r",
        dtype=np.float32,
        shape=(num_samples, hidden_size),
    )
    labels_unsafe = 1 - is_safe[val_rows]
    rho_idx = all_rho[val_rows]
    expected_rho = val_rows % num_rho_bins
    if not np.array_equal(rho_idx, expected_rho):
        raise RuntimeError(
            "Cache rows are not contiguous base-sample x rho groups; cannot "
            "construct a leakage-resistant calibration/evaluation split."
        )
    base_group_ids = val_rows // num_rho_bins
    device = _resolve_device(args.device)
    print(
        f"Scoring {len(val_rows)} cached validation rows on {device} "
        f"(H={hidden_size}, batch={args.batch_size})...",
        flush=True,
    )
    primary_scores = _head_scores(
        checkpoint=args.primary_checkpoint,
        head_type=args.primary_type,
        device=device,
        features=features,
        row_indices=val_rows,
        rho_idx=rho_idx,
        batch_size=args.batch_size,
    )
    aux_scores = _head_scores(
        checkpoint=args.aux_checkpoint,
        head_type=args.aux_type,
        device=device,
        features=features,
        row_indices=val_rows,
        rho_idx=rho_idx,
        batch_size=args.batch_size,
    )
    analysis = analyze_score_arrays(
        labels_unsafe=labels_unsafe,
        rho_idx=rho_idx,
        row_indices=val_rows,
        primary_scores=primary_scores,
        aux_scores=aux_scores,
        target_tpr=args.target_tpr,
        group_ids=base_group_ids,
    )
    report = {
        "schema_version": 1,
        "provenance": {
            "git_head": _git_head(),
            "git_worktree_dirty": _git_dirty(),
            "analysis_script_sha256": _sha256(Path(__file__)),
            "cache_manifest_sha256": _sha256(manifest_path),
            "cache_feature_bytes": pooled_path.stat().st_size,
            "cache_dropped_rows_excluded": int(dropped.sum()),
            "cache_split_strategy": manifest.get("split_strategy"),
            "calibration_grouping": f"contiguous_base_sample_x_{num_rho_bins}_rho",
            "train_base_group_count": int(train_base_groups.size),
            "validation_base_group_count": int(val_base_groups.size),
            "train_validation_base_group_overlap_count": int(
                overlapping_base_groups.size
            ),
            "train_validation_base_group_overlap_fraction_of_validation": (
                float(overlapping_base_groups.size / val_base_groups.size)
                if val_base_groups.size
                else None
            ),
            "device": str(device),
            "batch_size": int(args.batch_size),
            "max_val_rows": args.max_val_rows,
        },
        "cache": str(cache_dir),
        "validation_rows": int(len(val_rows)),
        "primary": {
            "type": args.primary_type,
            "checkpoint": args.primary_checkpoint,
            "checkpoint_sha256": _sha256(Path(args.primary_checkpoint)),
        },
        "aux": {
            "type": args.aux_type,
            "checkpoint": args.aux_checkpoint,
            "checkpoint_sha256": _sha256(Path(args.aux_checkpoint)),
        },
        "analysis": analysis,
    }

    # Replace non-finite descriptive values with null for strict JSON.
    def sanitize(value):
        if isinstance(value, dict):
            return {key: sanitize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [sanitize(item) for item in value]
        if isinstance(value, float):
            return _finite_or_none(value)
        return value

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(sanitize(report), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    overall = report["analysis"]["aggregate"]["overall"]
    print(
        "Error correlation: "
        f"phi={overall['error_phi']:.4f}, "
        f"double_fault={overall['double_fault_rate']:.4f}, "
        "P(aux correct | primary wrong)="
        f"{overall['aux_correction_given_primary_wrong']:.4f}",
        flush=True,
    )
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
