from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def _binary_auroc_np(scores: np.ndarray, labels_unsafe: np.ndarray) -> float | None:
    n_samples = int(labels_unsafe.shape[0])
    if n_samples == 0:
        return None

    n_unsafe = int(labels_unsafe.sum())
    n_safe = n_samples - n_unsafe
    if n_unsafe == 0 or n_safe == 0:
        return None

    try:
        auc = roc_auc_score(labels_unsafe, scores)
    except ValueError:
        return None
    return float(auc)


def _fpr_at_tpr_np(
    scores: np.ndarray,
    labels_unsafe: np.ndarray,
    target_tpr: float,
) -> float | None:
    point = _operating_point_at_tpr_np(scores, labels_unsafe, target_tpr)
    if point is None:
        return None
    return float(point["fpr"])


def _operating_point_at_tpr_np(
    scores: np.ndarray,
    labels_unsafe: np.ndarray,
    target_tpr: float,
) -> dict[str, float] | None:
    n_samples = int(labels_unsafe.shape[0])
    if n_samples == 0:
        return None

    n_unsafe = int(labels_unsafe.sum())
    n_safe = n_samples - n_unsafe
    if n_unsafe == 0 or n_safe == 0:
        return None

    try:
        fpr, tpr, thresholds = roc_curve(
            labels_unsafe,
            scores,
            pos_label=1,
            drop_intermediate=False,
        )
    except ValueError:
        return None

    valid = tpr >= target_tpr
    if not np.any(valid):
        return None

    valid_idx = np.flatnonzero(valid)
    valid_fpr = fpr[valid_idx]
    best_fpr = float(np.min(valid_fpr))
    best_idx = valid_idx[np.isclose(valid_fpr, best_fpr)]
    finite_thresholds = thresholds[best_idx][np.isfinite(thresholds[best_idx])]
    if finite_thresholds.size > 0:
        # Pick the least aggressive threshold among points with the same FPR.
        threshold = float(np.max(finite_thresholds))
    else:
        threshold = float(thresholds[best_idx[-1]])

    return {"fpr": best_fpr, "threshold": threshold}


def _brier_np(scores: np.ndarray, labels_unsafe: np.ndarray) -> float | None:
    n_samples = int(labels_unsafe.shape[0])
    if n_samples == 0:
        return None
    return float(np.mean((scores - labels_unsafe) ** 2))


def _ece_np(
    scores: np.ndarray,
    labels_unsafe: np.ndarray,
    num_bins: int,
) -> float | None:
    n_samples = int(labels_unsafe.shape[0])
    if n_samples == 0:
        return None
    if num_bins <= 0:
        raise ValueError(f"num_bins must be > 0. Got: {num_bins}")

    # Clamp numerically so a score of exactly 1.0 lands in the last bin.
    clipped = np.clip(scores, 0.0, 1.0 - 1e-12)
    bin_ids = np.floor(clipped * num_bins).astype(np.int64)
    total = float(n_samples)
    ece = 0.0

    for bin_idx in range(num_bins):
        mask = bin_ids == bin_idx
        if not np.any(mask):
            continue
        conf = float(np.mean(scores[mask]))
        acc = float(np.mean(labels_unsafe[mask]))
        ece += (float(np.sum(mask)) / total) * abs(acc - conf)

    return float(ece)


def compute_metrics_by_rho(
    *,
    rho_indices: list[int],
    scores: list[float],
    is_safe: list[int],
    num_bins: int,
    target_tpr: float,
    calibration_bins: int = 15,
) -> dict[str, object]:
    if not (len(rho_indices) == len(scores) == len(is_safe)):
        raise ValueError("rho_indices, scores, and is_safe must have equal lengths.")
    if num_bins <= 0:
        raise ValueError(f"num_bins must be > 0. Got: {num_bins}")
    if target_tpr <= 0.0 or target_tpr > 1.0:
        raise ValueError(f"target_tpr must be in (0, 1]. Got: {target_tpr}")

    rho_arr = np.asarray(rho_indices, dtype=np.int64)
    score_arr = np.asarray(scores, dtype=np.float64)
    safe_arr = np.asarray(is_safe, dtype=np.int64)
    label_unsafe_arr = 1 - safe_arr

    if rho_arr.size == 0:
        per_rho = [
            {
                "rho_idx": k,
                "num_samples": 0,
                "num_safe": 0,
                "num_unsafe": 0,
                "mean_risk": None,
                "auroc": None,
                "fpr_at_tpr": None,
                "threshold_at_tpr": None,
                "brier": None,
                "ece": None,
            }
            for k in range(num_bins)
        ]
        return {
            "macro_auroc": None,
            "macro_fpr_at_tpr": None,
            "macro_brier": None,
            "macro_ece": None,
            "overall_brier": None,
            "overall_ece": None,
            "valid_auroc_bins": 0,
            "valid_fpr_bins": 0,
            "per_rho": per_rho,
        }

    min_k = int(rho_arr.min())
    max_k = int(rho_arr.max())
    if min_k < 0 or max_k >= num_bins:
        raise ValueError(
            f"rho_indices must be within [0, {num_bins - 1}]. "
            f"Got min={min_k}, max={max_k}."
        )

    count_by_bin = np.bincount(rho_arr, minlength=num_bins)
    sum_risk_by_bin = np.bincount(rho_arr, weights=score_arr, minlength=num_bins)

    order = np.argsort(rho_arr, kind="stable")
    rho_sorted = rho_arr[order]
    score_sorted = score_arr[order]
    label_sorted = label_unsafe_arr[order]
    boundaries = np.searchsorted(
        rho_sorted,
        np.arange(num_bins + 1),
        side="left",
    )

    per_rho: list[dict[str, object]] = []
    aurocs: list[float] = []
    fprs: list[float] = []
    briers: list[float] = []
    eces: list[float] = []

    for k in range(num_bins):
        start = int(boundaries[k])
        end = int(boundaries[k + 1])
        n_samples = int(count_by_bin[k])
        n_unsafe = int(label_sorted[start:end].sum()) if n_samples > 0 else 0
        n_safe = n_samples - n_unsafe

        if n_samples > 0:
            scores_k = score_sorted[start:end]
            labels_k = label_sorted[start:end]
            auc = _binary_auroc_np(scores_k, labels_k)
            operating_point = _operating_point_at_tpr_np(
                scores_k,
                labels_k,
                float(target_tpr),
            )
            fpr = (
                None
                if operating_point is None
                else float(operating_point["fpr"])
            )
            threshold = (
                None
                if operating_point is None
                else float(operating_point["threshold"])
            )
            brier = _brier_np(scores_k, labels_k)
            ece = _ece_np(scores_k, labels_k, int(calibration_bins))
            mean_risk = float(sum_risk_by_bin[k] / n_samples)
        else:
            auc = None
            fpr = None
            threshold = None
            brier = None
            ece = None
            mean_risk = None

        if auc is not None:
            aurocs.append(auc)
        if fpr is not None:
            fprs.append(fpr)
        if brier is not None:
            briers.append(brier)
        if ece is not None:
            eces.append(ece)

        per_rho.append(
            {
                "rho_idx": k,
                "num_samples": n_samples,
                "num_safe": n_safe,
                "num_unsafe": n_unsafe,
                "mean_risk": mean_risk,
                "auroc": auc,
                "fpr_at_tpr": fpr,
                "threshold_at_tpr": threshold,
                "brier": brier,
                "ece": ece,
            }
        )

    macro_auroc = float(sum(aurocs) / len(aurocs)) if aurocs else None
    macro_fpr = float(sum(fprs) / len(fprs)) if fprs else None
    macro_brier = float(sum(briers) / len(briers)) if briers else None
    macro_ece = float(sum(eces) / len(eces)) if eces else None
    overall_brier = _brier_np(score_arr, label_unsafe_arr)
    overall_ece = _ece_np(score_arr, label_unsafe_arr, int(calibration_bins))

    return {
        "macro_auroc": macro_auroc,
        "macro_fpr_at_tpr": macro_fpr,
        "macro_brier": macro_brier,
        "macro_ece": macro_ece,
        "overall_brier": overall_brier,
        "overall_ece": overall_ece,
        "valid_auroc_bins": len(aurocs),
        "valid_fpr_bins": len(fprs),
        "per_rho": per_rho,
    }
