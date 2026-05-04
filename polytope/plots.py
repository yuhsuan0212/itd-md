from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

# Avoid matplotlib config writes under unwritable $HOME in some environments.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from polytope.model import ConceptEncoder, TimeDependentPolytope, TimeIndependentPolytope


def collect_scores_labels_by_rho(
    *,
    model: torch.nn.Module,
    is_time_dependent: bool,
    val_loader: Any,
    device: torch.device,
    num_bins: int,
    encoder: ConceptEncoder | None = None,
) -> dict[int, dict[str, torch.Tensor]]:
    model.eval()
    if encoder is not None:
        encoder.eval()

    scores_by_rho: dict[int, list[torch.Tensor]] = {i: [] for i in range(num_bins)}
    labels_by_rho: dict[int, list[torch.Tensor]] = {i: [] for i in range(num_bins)}

    with torch.no_grad():
        for embeddings, is_safe, rho_idx, _rho_value in val_loader:
            embeddings = embeddings.to(device)
            is_safe = is_safe.to(device)
            rho_idx = rho_idx.to(device)

            if encoder is not None:
                embeddings = encoder(embeddings.float())

            if is_time_dependent:
                outputs = model(embeddings, rho_idx)
            else:
                outputs = model(embeddings)
            scores = outputs["risk"]

            labels_unsafe = (1 - is_safe.long()).to(torch.long)
            unique_rhos = rho_idx.unique()
            for r in unique_rhos:
                k = int(r.item())
                if k < 0 or k >= num_bins:
                    continue
                mask = rho_idx == r
                scores_by_rho[k].append(scores[mask].detach().cpu())
                labels_by_rho[k].append(labels_unsafe[mask].detach().cpu())

    result: dict[int, dict[str, torch.Tensor]] = {}
    for i in range(num_bins):
        if scores_by_rho[i]:
            result[i] = {
                "scores": torch.cat(scores_by_rho[i], dim=0),
                "labels": torch.cat(labels_by_rho[i], dim=0),
            }
        else:
            result[i] = {
                "scores": torch.tensor([], dtype=torch.float32),
                "labels": torch.tensor([], dtype=torch.long),
            }
    return result


def compute_facet_utilization(
    *,
    model: TimeDependentPolytope,
    val_loader: Any,
    device: torch.device,
    num_bins: int,
    encoder: ConceptEncoder | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    if encoder is not None:
        encoder.eval()
    num_facets = int(model.num_facets)

    act_sum = torch.zeros(num_bins, num_facets, device=device)
    count = torch.zeros(num_bins, device=device)

    normals = model.normalized_facets()
    with torch.no_grad():
        for embeddings, _is_safe, rho_idx, _rho_value in val_loader:
            embeddings = embeddings.to(device)
            rho_idx = rho_idx.to(device)

            if encoder is not None:
                embeddings = encoder(embeddings.float())

            scores = embeddings @ normals.t()
            thresholds = model.b_table[rho_idx]
            active = scores > thresholds

            unique_rhos = rho_idx.unique()
            for r in unique_rhos:
                k = int(r.item())
                if k < 0 or k >= num_bins:
                    continue
                mask = rho_idx == r
                act_sum[k] += active[mask].float().sum(dim=0)
                count[k] += mask.sum()

    act_rates = act_sum / count.clamp(min=1).unsqueeze(1)
    act_overall = act_rates.mean(dim=0)
    return act_rates.detach().cpu(), act_overall.detach().cpu()


def _score_stats(scores_np: np.ndarray) -> dict[str, float | None]:
    if scores_np.size == 0:
        return {"mean": None, "std": None}
    return {
        "mean": float(scores_np.mean()),
        "std": float(scores_np.std()),
    }


def compute_bucket_metrics(
    scores_np: np.ndarray,
    labels_unsafe_np: np.ndarray,
    tpr_targets: list[float],
) -> dict[str, Any]:
    labels_unsafe_np = labels_unsafe_np.astype(np.int64)
    scores_np = scores_np.astype(np.float64)

    n = int(labels_unsafe_np.shape[0])
    n_unsafe = int(np.sum(labels_unsafe_np == 1))
    n_safe = int(np.sum(labels_unsafe_np == 0))

    metrics: dict[str, Any] = {
        "counts": {"n": n, "n_safe": n_safe, "n_unsafe": n_unsafe},
        "score_stats": {
            "all": _score_stats(scores_np),
            "safe": _score_stats(scores_np[labels_unsafe_np == 0]),
            "unsafe": _score_stats(scores_np[labels_unsafe_np == 1]),
        },
    }

    if n == 0 or len(np.unique(labels_unsafe_np)) < 2:
        metrics.update(
            {
                "auroc": None,
                "auprc": None,
                "fpr_at_tpr": {str(t): None for t in tpr_targets},
                "thr_at_tpr": {str(t): None for t in tpr_targets},
                "roc_curve": None,
                "pr_curve": None,
            }
        )
        return metrics

    auroc = float(roc_auc_score(labels_unsafe_np, scores_np))
    auprc = float(average_precision_score(labels_unsafe_np, scores_np))
    fpr, tpr, thr = roc_curve(labels_unsafe_np, scores_np)
    prec, rec, pr_thr = precision_recall_curve(labels_unsafe_np, scores_np)

    fpr_at_tpr: dict[str, float | None] = {}
    thr_at_tpr: dict[str, float | None] = {}
    for target in tpr_targets:
        idx = np.where(tpr >= target)[0]
        if idx.size == 0:
            fpr_at_tpr[str(target)] = None
            thr_at_tpr[str(target)] = None
        else:
            j = int(idx[0])
            fpr_at_tpr[str(target)] = float(fpr[j])
            thr_at_tpr[str(target)] = float(thr[j])

    metrics.update(
        {
            "auroc": auroc,
            "auprc": auprc,
            "fpr_at_tpr": fpr_at_tpr,
            "thr_at_tpr": thr_at_tpr,
            "roc_curve": {"fpr": fpr, "tpr": tpr, "thr": thr},
            "pr_curve": {"prec": prec, "rec": rec, "thr": pr_thr},
        }
    )
    return metrics


def _serialize_curve(
    curve: dict[str, np.ndarray] | None,
) -> dict[str, list[float]] | None:
    if curve is None:
        return None
    return {k: curve[k].tolist() for k in curve}


def _bucket_metrics_to_json(rho: float, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "rho": float(rho),
        "counts": metrics["counts"],
        "auroc": metrics["auroc"],
        "auprc": metrics["auprc"],
        "fpr_at_tpr": metrics["fpr_at_tpr"],
        "thr_at_tpr": metrics["thr_at_tpr"],
        "score_stats": metrics["score_stats"],
        "roc_curve": _serialize_curve(metrics["roc_curve"]),
        "pr_curve": _serialize_curve(metrics["pr_curve"]),
    }


def _nan_list(values: list[float | None]) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in values], dtype=float)


def _plot_metric_vs_rho(
    path: Path,
    rhos: np.ndarray,
    series: list[tuple[str, list[float | None]]],
    ylabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    markers = ["o", "s", "^", "x"]
    for i, (label, values) in enumerate(series):
        ax.plot(rhos, _nan_list(values), marker=markers[i % len(markers)], label=label)
    ax.set_xlabel("rho")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if series:
        ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_counts_vs_rho(
    path: Path, rhos: np.ndarray, counts: list[dict[str, int]]
) -> None:
    n_safe = [int(c.get("n_safe", 0)) for c in counts]
    n_unsafe = [int(c.get("n_unsafe", 0)) for c in counts]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(rhos, n_safe, marker="o", label="safe")
    ax.plot(rhos, n_unsafe, marker="s", label="unsafe")
    ax.set_xlabel("rho")
    ax.set_ylabel("count")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_curve_overlay(
    path: Path,
    rhos: np.ndarray,
    metrics_list: list[dict[str, Any]],
    curve_key: str,
    xlabel: str,
    ylabel: str,
    add_diag: bool,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.2))

    for i, metrics in enumerate(metrics_list):
        curve = metrics.get(curve_key)
        if curve is None:
            continue
        if curve_key == "roc_curve":
            x_vals = curve["fpr"]
            y_vals = curve["tpr"]
        else:
            x_vals = curve["rec"]
            y_vals = curve["prec"]
        ax.plot(x_vals, y_vals, label=f"rho={rhos[i]:.3f}")

    if add_diag:
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_score_histograms(
    path: Path,
    rhos: np.ndarray,
    scores_labels: dict[int, dict[str, torch.Tensor]],
    num_bins: int,
    n_cols: int = 4,
) -> None:
    all_scores = []
    for i in range(num_bins):
        scores = scores_labels[i]["scores"].numpy()
        if scores.size > 0:
            all_scores.append(scores)
    if all_scores:
        all_scores_np = np.concatenate(all_scores)
    else:
        all_scores_np = np.array([], dtype=np.float64)

    use_log = all_scores_np.size > 0 and float(np.nanmax(all_scores_np)) > 50.0
    if use_log:
        all_scores_plot = np.log1p(all_scores_np)
        xlabel = "log1p(violation)"
    else:
        all_scores_plot = all_scores_np
        xlabel = "violation"

    if all_scores_plot.size > 0:
        bins = np.histogram_bin_edges(all_scores_plot, bins=30)
    else:
        bins = 30

    n_rows = int(math.ceil(num_bins / n_cols))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.0 * n_cols, 3.0 * n_rows),
        squeeze=False,
    )
    axes_flat = axes.flatten()

    for i in range(num_bins):
        ax = axes_flat[i]
        scores = scores_labels[i]["scores"].numpy()
        labels = scores_labels[i]["labels"].numpy()

        if use_log:
            scores = np.log1p(scores)

        safe_scores = scores[labels == 0]
        unsafe_scores = scores[labels == 1]

        if safe_scores.size > 0:
            ax.hist(safe_scores, bins=bins, alpha=0.5, label="safe")
        if unsafe_scores.size > 0:
            ax.hist(unsafe_scores, bins=bins, alpha=0.5, label="unsafe")

        if safe_scores.size == 0 or unsafe_scores.size == 0:
            ax.text(
                0.5,
                0.9,
                "single-class",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8,
            )

        ax.set_title(f"rho={rhos[i]:.3f}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("count")
        if i == 0:
            handles, labels_legend = ax.get_legend_handles_labels()
            if handles:
                ax.legend(fontsize=8)

    for j in range(num_bins, len(axes_flat)):
        fig.delaxes(axes_flat[j])

    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_facet_utilization_heatmap(
    path: Path, act_rates: torch.Tensor, rhos: np.ndarray
) -> None:
    act_np = act_rates.numpy()

    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    im = ax.imshow(act_np, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xlabel("facet index")
    ax.set_ylabel("rho index")
    ax.set_yticks(range(len(rhos)))
    ax.set_yticklabels([f"{rho:.3f}" for rho in rhos])
    fig.colorbar(im, ax=ax, label="activation rate")
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _facet_concentration_stats(
    act_rates: torch.Tensor,
    *,
    active_threshold: float = 1e-4,
) -> dict[str, Any]:
    act_np = act_rates.numpy().astype(np.float64)
    num_bins = int(act_np.shape[0])

    dominant_share: list[float | None] = []
    hhi_vals: list[float | None] = []
    effective_facets: list[float | None] = []
    active_facets: list[int] = []

    for k in range(num_bins):
        row = np.clip(act_np[k], a_min=0.0, a_max=None)
        total = float(row.sum())
        if total <= 0:
            dominant_share.append(None)
            hhi_vals.append(None)
            effective_facets.append(None)
            active_facets.append(0)
            continue

        probs = row / total
        hhi = float(np.sum(probs**2))
        dominant = float(np.max(probs))
        eff = float(1.0 / hhi) if hhi > 0 else None

        dominant_share.append(dominant)
        hhi_vals.append(hhi)
        effective_facets.append(eff)
        active_facets.append(int(np.sum(row > float(active_threshold))))

    def _mean_valid(values: list[float | None]) -> float | None:
        arr = np.asarray(
            [np.nan if v is None else float(v) for v in values],
            dtype=np.float64,
        )
        if not np.isfinite(arr).any():
            return None
        return float(np.nanmean(arr))

    return {
        "dominant_share_by_rho": dominant_share,
        "hhi_by_rho": hhi_vals,
        "effective_facets_by_rho": effective_facets,
        "active_facets_by_rho": active_facets,
        "dominant_share_mean": _mean_valid(dominant_share),
        "hhi_mean": _mean_valid(hhi_vals),
        "effective_facets_mean": _mean_valid(effective_facets),
        "active_facets_mean": float(np.mean(active_facets)) if active_facets else 0.0,
        "active_threshold": float(active_threshold),
    }


def _plot_training_curves(
    path: Path, history: dict[str, dict[str, list[float | int | None]]]
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    mapping = [
        ("time_dependent", "time-dependent"),
        ("time_independent", "time-independent"),
    ]
    for key, label in mapping:
        if key not in history:
            continue
        epochs = history[key].get("epoch", [])
        train_loss = history[key].get("train_loss", [])
        val_macro_auroc = history[key].get("val_macro_auroc", [])
        if not epochs:
            continue

        axes[0].plot(epochs, train_loss, marker="o", label=label)
        axes[1].plot(epochs, _nan_list(list(val_macro_auroc)), marker="o", label=label)

    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("train_loss")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("val_macro_auroc")
    axes[1].grid(True, alpha=0.3)

    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend()

    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _fmt_csv(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return value


def _extract_series(
    bucket_metrics: list[dict[str, Any]] | None,
    key: str,
) -> list[float | None] | None:
    if bucket_metrics is None:
        return None
    if key == "auroc":
        return [m.get("auroc") for m in bucket_metrics]
    if key == "auprc":
        return [m.get("auprc") for m in bucket_metrics]
    raise ValueError(f"Unsupported key: {key}")


def build_evaluation_plots(
    *,
    output_dir: Path,
    rho_grid: torch.Tensor,
    val_loader: Any | None = None,
    td_val_loader: Any | None = None,
    ti_val_loader: Any | None = None,
    device: torch.device,
    td_model: TimeDependentPolytope | None,
    ti_model: TimeIndependentPolytope | None,
    td_encoder: ConceptEncoder | None = None,
    ti_encoder: ConceptEncoder | None = None,
    tpr_targets: list[float],
    training_history: dict[str, dict[str, list[float | int | None]]],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    rhos = rho_grid.detach().cpu().numpy().astype(float)
    num_bins = int(rho_grid.shape[0])
    td_loader = td_val_loader if td_val_loader is not None else val_loader
    ti_loader = ti_val_loader if ti_val_loader is not None else val_loader

    td_scores_labels: dict[int, dict[str, torch.Tensor]] | None = None
    ti_scores_labels: dict[int, dict[str, torch.Tensor]] | None = None
    td_bucket_metrics: list[dict[str, Any]] | None = None
    ti_bucket_metrics: list[dict[str, Any]] | None = None

    if td_model is not None:
        if td_loader is None:
            raise ValueError("td_model was provided but no TD validation loader is available.")
        td_scores_labels = collect_scores_labels_by_rho(
            model=td_model,
            is_time_dependent=True,
            val_loader=td_loader,
            device=device,
            num_bins=num_bins,
            encoder=td_encoder,
        )
        td_bucket_metrics = []
        for i in range(num_bins):
            scores_np = td_scores_labels[i]["scores"].numpy()
            labels_np = td_scores_labels[i]["labels"].numpy()
            td_bucket_metrics.append(
                compute_bucket_metrics(scores_np, labels_np, tpr_targets)
            )

        td_by_rho_json = [
            _bucket_metrics_to_json(float(rhos[i]), td_bucket_metrics[i])
            for i in range(num_bins)
        ]
        with (output_dir / "metrics_by_rho_time_dependent.json").open(
            "w", encoding="utf-8"
        ) as f:
            import json

            json.dump(
                {
                    "rhos_grid": rhos.tolist(),
                    "tpr_targets": tpr_targets,
                    "by_rho": td_by_rho_json,
                },
                f,
                indent=2,
            )

    if ti_model is not None:
        if ti_loader is None:
            raise ValueError("ti_model was provided but no TI validation loader is available.")
        ti_scores_labels = collect_scores_labels_by_rho(
            model=ti_model,
            is_time_dependent=False,
            val_loader=ti_loader,
            device=device,
            num_bins=num_bins,
            encoder=ti_encoder,
        )
        ti_bucket_metrics = []
        for i in range(num_bins):
            scores_np = ti_scores_labels[i]["scores"].numpy()
            labels_np = ti_scores_labels[i]["labels"].numpy()
            ti_bucket_metrics.append(
                compute_bucket_metrics(scores_np, labels_np, tpr_targets)
            )

        ti_by_rho_json = [
            _bucket_metrics_to_json(float(rhos[i]), ti_bucket_metrics[i])
            for i in range(num_bins)
        ]
        with (output_dir / "metrics_by_rho_time_independent.json").open(
            "w", encoding="utf-8"
        ) as f:
            import json

            json.dump(
                {
                    "rhos_grid": rhos.tolist(),
                    "tpr_targets": tpr_targets,
                    "by_rho": ti_by_rho_json,
                },
                f,
                indent=2,
            )

    summary_path = output_dir / "metrics_summary.csv"
    target_keys = [str(float(t)) for t in tpr_targets]
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header: list[str] = [
            "rho",
            "n",
            "n_safe",
            "n_unsafe",
            "td_auroc",
            "td_auprc",
            "ti_auroc",
            "ti_auprc",
        ]
        for target in target_keys:
            header.append(f"td_fpr@{target}")
            header.append(f"td_thr@{target}")
        for target in target_keys:
            header.append(f"ti_fpr@{target}")
            header.append(f"ti_thr@{target}")
        writer.writerow(header)

        for i in range(num_bins):
            td_m = td_bucket_metrics[i] if td_bucket_metrics is not None else None
            ti_m = ti_bucket_metrics[i] if ti_bucket_metrics is not None else None
            counts = (
                td_m["counts"]
                if td_m is not None
                else (
                    ti_m["counts"]
                    if ti_m is not None
                    else {"n": 0, "n_safe": 0, "n_unsafe": 0}
                )
            )

            row = [
                _fmt_csv(float(rhos[i])),
                _fmt_csv(counts.get("n")),
                _fmt_csv(counts.get("n_safe")),
                _fmt_csv(counts.get("n_unsafe")),
                _fmt_csv(td_m.get("auroc") if td_m else None),
                _fmt_csv(td_m.get("auprc") if td_m else None),
                _fmt_csv(ti_m.get("auroc") if ti_m else None),
                _fmt_csv(ti_m.get("auprc") if ti_m else None),
            ]
            for target in target_keys:
                row.append(_fmt_csv(td_m["fpr_at_tpr"].get(target) if td_m else None))
                row.append(_fmt_csv(td_m["thr_at_tpr"].get(target) if td_m else None))
            for target in target_keys:
                row.append(_fmt_csv(ti_m["fpr_at_tpr"].get(target) if ti_m else None))
                row.append(_fmt_csv(ti_m["thr_at_tpr"].get(target) if ti_m else None))
            writer.writerow(row)

    auroc_series: list[tuple[str, list[float | None]]] = []
    auprc_series: list[tuple[str, list[float | None]]] = []
    if td_bucket_metrics is not None:
        auroc_series.append(
            ("time-dependent", _extract_series(td_bucket_metrics, "auroc") or [])
        )
        auprc_series.append(
            ("time-dependent", _extract_series(td_bucket_metrics, "auprc") or [])
        )
    if ti_bucket_metrics is not None:
        auroc_series.append(
            ("time-independent", _extract_series(ti_bucket_metrics, "auroc") or [])
        )
        auprc_series.append(
            ("time-independent", _extract_series(ti_bucket_metrics, "auprc") or [])
        )

    if auroc_series:
        _plot_metric_vs_rho(plots_dir / "auroc_vs_rho.png", rhos, auroc_series, "AUROC")
    if auprc_series:
        _plot_metric_vs_rho(plots_dir / "auprc_vs_rho.png", rhos, auprc_series, "AUPRC")

    for target in tpr_targets:
        series: list[tuple[str, list[float | None]]] = []
        if td_bucket_metrics is not None:
            series.append(
                (
                    "time-dependent",
                    [m["fpr_at_tpr"].get(str(target)) for m in td_bucket_metrics],
                )
            )
        if ti_bucket_metrics is not None:
            series.append(
                (
                    "time-independent",
                    [m["fpr_at_tpr"].get(str(target)) for m in ti_bucket_metrics],
                )
            )
        if series:
            _plot_metric_vs_rho(
                plots_dir / f"fpr_at_tpr_{target:.2f}_vs_rho.png",
                rhos,
                series,
                f"FPR@TPR={target:.2f}",
            )

    base_counts = None
    if td_bucket_metrics is not None:
        base_counts = [m["counts"] for m in td_bucket_metrics]
    elif ti_bucket_metrics is not None:
        base_counts = [m["counts"] for m in ti_bucket_metrics]
    if base_counts is not None:
        _plot_counts_vs_rho(plots_dir / "counts_vs_rho.png", rhos, base_counts)

    if td_bucket_metrics is not None:
        _plot_curve_overlay(
            plots_dir / "roc_curves_overlay_time_dependent.png",
            rhos,
            td_bucket_metrics,
            "roc_curve",
            "FPR",
            "TPR",
            add_diag=True,
        )
        _plot_curve_overlay(
            plots_dir / "pr_curves_overlay_time_dependent.png",
            rhos,
            td_bucket_metrics,
            "pr_curve",
            "Recall",
            "Precision",
            add_diag=False,
        )

    if ti_bucket_metrics is not None:
        _plot_curve_overlay(
            plots_dir / "roc_curves_overlay_time_independent.png",
            rhos,
            ti_bucket_metrics,
            "roc_curve",
            "FPR",
            "TPR",
            add_diag=True,
        )
        _plot_curve_overlay(
            plots_dir / "pr_curves_overlay_time_independent.png",
            rhos,
            ti_bucket_metrics,
            "pr_curve",
            "Recall",
            "Precision",
            add_diag=False,
        )

    if td_scores_labels is not None:
        _plot_score_histograms(
            plots_dir / "score_hist_by_rho_time_dependent.png",
            rhos,
            td_scores_labels,
            num_bins,
        )

    if ti_scores_labels is not None:
        _plot_score_histograms(
            plots_dir / "score_hist_by_rho_time_independent.png",
            rhos,
            ti_scores_labels,
            num_bins,
        )

    facet_utilization_artifact: dict[str, Any] | None = None
    facet_concentration_artifact: dict[str, Any] | None = None
    if td_model is not None:
        act_rates, act_overall = compute_facet_utilization(
            model=td_model,
            val_loader=td_loader,
            device=device,
            num_bins=num_bins,
            encoder=td_encoder,
        )
        _plot_facet_utilization_heatmap(
            plots_dir / "facet_utilization_heatmap.png",
            act_rates,
            rhos,
        )
        facet_concentration_artifact = _facet_concentration_stats(
            act_rates,
            active_threshold=1e-4,
        )
        _plot_metric_vs_rho(
            plots_dir / "dominant_share_vs_rho.png",
            rhos,
            [("time-dependent", facet_concentration_artifact["dominant_share_by_rho"])],
            "dominant facet share",
        )
        _plot_metric_vs_rho(
            plots_dir / "effective_facets_vs_rho.png",
            rhos,
            [
                (
                    "time-dependent",
                    facet_concentration_artifact["effective_facets_by_rho"],
                )
            ],
            "effective facets",
        )
        _plot_metric_vs_rho(
            plots_dir / "hhi_vs_rho.png",
            rhos,
            [("time-dependent", facet_concentration_artifact["hhi_by_rho"])],
            "HHI",
        )
        facet_utilization_artifact = {
            "rhos_grid": rhos.tolist(),
            "activation_by_rho": act_rates.tolist(),
            "activation_per_facet": act_overall.tolist(),
            "concentration": facet_concentration_artifact,
        }

        with (output_dir / "facet_utilization.json").open("w", encoding="utf-8") as f:
            import json

            json.dump(facet_utilization_artifact, f, indent=2)
        with (output_dir / "facet_utilization_stats.json").open(
            "w", encoding="utf-8"
        ) as f:
            import json

            json.dump(
                {
                    "rhos_grid": rhos.tolist(),
                    "stats": facet_concentration_artifact,
                },
                f,
                indent=2,
            )

    _plot_training_curves(plots_dir / "training_curves.png", training_history)

    return {
        "plots_dir": str(plots_dir),
        "summary_csv": str(summary_path),
        "has_time_dependent": td_model is not None,
        "has_time_independent": ti_model is not None,
        "facet_utilization": facet_utilization_artifact,
        "facet_utilization_stats": facet_concentration_artifact,
    }
