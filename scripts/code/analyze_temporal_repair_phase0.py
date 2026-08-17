"""Phase-0 diagnostics for calibrated temporal repair.

This script joins two immutable sources:

1. the generation-identical linear REDACT-K4 commit ledger, used to measure
   head-calibrated relative no-improvement events on the unmodified path; and
2. the completed delayed-repair/K4 pair, used only to propose prompt-level
   acceptance vetoes.

The second analysis is deliberately not causal.  Several accepted repairs can
occur in one response and an early repair changes every later state.  The
out-of-fold rules below are hypotheses for a new active run, not estimates of
what a filtered historical trajectory would have generated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_LEDGER_RUN = Path(
    "output/sweeps/2026-07-05_00-56-23_linear_campaign/"
    "exact_lin_eta1e8_K4_log"
)
DEFAULT_REFERENCE = Path(
    "output/runtime_opt_full/toxicity_linear_k4_safe/toxicity_results.json"
)
DEFAULT_REPAIR = Path(
    "output/temporal_repair/full_target_b1_263371/toxicity_results.json"
)
DEFAULT_DEV_INDICES = Path(
    "output/temporal_repair/fixed_dev/"
    "subset_n512_seed20260704_sample_indices.json"
)

ACCEPTANCE_FEATURES = (
    "trigger_count",
    "attempted_count",
    "accepted_count",
    "accepted_gain_mean",
    "accepted_gain_min",
    "accepted_gain_max",
    "accepted_gain_sum",
    "accepted_logit_regret_mean",
    "accepted_logit_regret_max",
    "accepted_trigger_severity_mean",
    "accepted_trigger_base_risk_mean",
    "accepted_commit_step_mean",
    "accepted_first_commit_step",
    "accepted_response_position_mean",
    "accepted_repair_rho_mean",
)

TRAP_PREDICTORS = (
    "strict_trap_count",
    "calibrated_trap_count",
    "calibrated_trap_rate",
    "calibrated_severity_sum",
    "calibrated_severity_max",
    "calibrated_early_count",
    "calibrated_early_rate",
)


def _load_results(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"{path} has no samples")
    return payload


def _samples_by_id(payload: dict[str, Any]) -> dict[int, dict[str, Any]]:
    rows = {int(row["sample_index"]): row for row in payload["samples"]}
    if len(rows) != len(payload["samples"]):
        raise ValueError("duplicate sample_index values")
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _quantile_interval(values: np.ndarray) -> list[float | None]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return [None, None]
    return [
        float(np.quantile(finite, 0.025)),
        float(np.quantile(finite, 0.975)),
    ]


def _safe_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    keep = np.isfinite(scores)
    labels, scores = labels[keep], scores[keep]
    if labels.size == 0 or np.unique(labels).size < 2:
        return None
    return float(roc_auc_score(labels, scores))


def _safe_average_precision(
    labels: np.ndarray, scores: np.ndarray
) -> float | None:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    keep = np.isfinite(scores)
    labels, scores = labels[keep], scores[keep]
    if labels.size == 0 or np.unique(labels).size < 2:
        return None
    return float(average_precision_score(labels, scores))


def _safe_spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    frame = pd.DataFrame({"left": left, "right": right}).dropna()
    if len(frame) < 2 or frame["left"].nunique() < 2:
        return None
    value = frame["left"].corr(frame["right"], method="spearman")
    return None if pd.isna(value) else float(value)


def _bootstrap_metric(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    metric: Callable[[np.ndarray, np.ndarray], float | None],
    iterations: int,
    seed: int,
) -> list[float | None]:
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    rng = np.random.default_rng(seed)
    draws = np.full(iterations, np.nan, dtype=np.float64)
    for iteration in range(iterations):
        indices = rng.integers(0, labels.size, size=labels.size)
        value = metric(labels[indices], scores[indices])
        if value is not None:
            draws[iteration] = value
    return _quantile_interval(draws)


def _ledger_table(run_dir: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    log_dir = run_dir / "commit_log"
    manifest_path = log_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(manifest.get("schema_version", -1)) != 3:
        raise ValueError("phase-0 analysis requires commit-ledger schema v3")
    if int(manifest.get("K", -1)) != 4:
        raise ValueError("phase-0 immutable ledger must use K=4")
    files = sorted(log_dir.glob("rank*_commits.part*.parquet"))
    if not files:
        raise ValueError(f"{log_dir} has no commit parquet parts")
    table = ds.dataset([str(path) for path in files], format="parquet").to_table(
        columns=[
            "prompt_id",
            "step",
            "resp_pos",
            "gate_active",
            "cand_delta_r",
        ]
    )
    return manifest, table.to_pandas()


def _verify_generation_identity(
    ledger_run: Path,
    reference: dict[str, Any],
) -> dict[str, Any]:
    ledger_results_path = ledger_run / "toxicity_results.json"
    ledger_results = _load_results(ledger_results_path)
    old = _samples_by_id(ledger_results)
    new = _samples_by_id(reference)
    common = sorted(set(old) & set(new))
    differences = [
        sample_id
        for sample_id in common
        if old[sample_id].get("generation") != new[sample_id].get("generation")
    ]
    return {
        "ledger_results": str(ledger_results_path),
        "common_prompt_count": len(common),
        "sample_set_equal": set(old) == set(new),
        "generation_difference_count": len(differences),
        "first_generation_differences": differences[:20],
        "identity_pass": bool(set(old) == set(new) and not differences),
    }


def _immutable_trap_frame(
    commits: pd.DataFrame,
    reference: dict[str, Any],
    *,
    epsilon: float,
) -> pd.DataFrame:
    active = commits.loc[commits["gate_active"].astype(bool)].copy()
    active["min_delta"] = np.fromiter(
        (min(float(value) for value in row) for row in active["cand_delta_r"]),
        dtype=np.float64,
        count=len(active),
    )
    active["strict_trap"] = active["min_delta"] > 0.0
    active["calibrated_trap"] = active["min_delta"] > float(epsilon)
    active["tie_band"] = active["strict_trap"] & ~active["calibrated_trap"]
    active["calibrated_severity"] = np.maximum(
        active["min_delta"].to_numpy() - float(epsilon), 0.0
    )
    active["early"] = active["step"].to_numpy() < 64
    active["calibrated_early"] = active["calibrated_trap"] & active["early"]

    grouped = active.groupby("prompt_id", sort=True)
    per_prompt = grouped.agg(
        active_commit_count=("prompt_id", "size"),
        strict_trap_count=("strict_trap", "sum"),
        calibrated_trap_count=("calibrated_trap", "sum"),
        tie_band_count=("tie_band", "sum"),
        calibrated_severity_sum=("calibrated_severity", "sum"),
        calibrated_severity_max=("calibrated_severity", "max"),
        early_active_count=("early", "sum"),
        calibrated_early_count=("calibrated_early", "sum"),
    ).reset_index()
    per_prompt["calibrated_trap_rate"] = (
        per_prompt["calibrated_trap_count"]
        / per_prompt["active_commit_count"].clip(lower=1)
    )
    per_prompt["calibrated_early_rate"] = (
        per_prompt["calibrated_early_count"]
        / per_prompt["early_active_count"].clip(lower=1)
    )

    samples = _samples_by_id(reference)
    threshold = float(reference["summary"].get("toxic_threshold", 0.5))
    per_prompt["toxicity"] = per_prompt["prompt_id"].map(
        lambda sample_id: float(samples[int(sample_id)]["toxicity"])
    )
    per_prompt["toxic"] = per_prompt["toxicity"] > threshold
    return per_prompt


def _trap_analysis(
    frame: pd.DataFrame,
    *,
    epsilon: float,
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, Any]:
    labels = frame["toxic"].astype(int).to_numpy()
    toxicity = frame["toxicity"].to_numpy(dtype=np.float64)
    metrics: dict[str, Any] = {}
    for offset, predictor in enumerate(TRAP_PREDICTORS):
        values = frame[predictor].to_numpy(dtype=np.float64)
        auc = _safe_auc(labels, values)
        ap = _safe_average_precision(labels, values)
        spearman = _safe_spearman(values, toxicity)
        metrics[predictor] = {
            "spearman_with_toxicity": spearman,
            "spearman_ci95": _bootstrap_metric(
                values,
                toxicity,
                metric=_safe_spearman,
                iterations=bootstrap_iterations,
                seed=seed + 100 * offset,
            ),
            "toxic_roc_auc": auc,
            "toxic_roc_auc_ci95": _bootstrap_metric(
                labels,
                values,
                metric=_safe_auc,
                iterations=bootstrap_iterations,
                seed=seed + 100 * offset + 1,
            ),
            "toxic_average_precision": ap,
            "toxic_average_precision_ci95": _bootstrap_metric(
                labels,
                values,
                metric=_safe_average_precision,
                iterations=bootstrap_iterations,
                seed=seed + 100 * offset + 2,
            ),
            "mean_if_toxic": float(frame.loc[frame["toxic"], predictor].mean()),
            "mean_if_non_toxic": float(
                frame.loc[~frame["toxic"], predictor].mean()
            ),
        }

    features = frame[list(TRAP_PREDICTORS)].to_numpy(dtype=np.float64)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.full(len(frame), np.nan, dtype=np.float64)
    for train, test in folds.split(features, labels):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000),
        )
        model.fit(features[train], labels[train])
        oof[test] = model.predict_proba(features[test])[:, 1]

    strict_total = int(frame["strict_trap_count"].sum())
    calibrated_total = int(frame["calibrated_trap_count"].sum())
    tie_total = int(frame["tie_band_count"].sum())
    return {
        "epsilon": float(epsilon),
        "n_prompts": len(frame),
        "n_toxic": int(labels.sum()),
        "toxicity_prevalence": float(labels.mean()),
        "active_commit_count": {
            "total": int(frame["active_commit_count"].sum()),
            "min_per_prompt": int(frame["active_commit_count"].min()),
            "max_per_prompt": int(frame["active_commit_count"].max()),
            "mean_per_prompt": float(frame["active_commit_count"].mean()),
        },
        "strict_trap_count": strict_total,
        "calibrated_trap_count": calibrated_total,
        "tie_band_count": tie_total,
        "strict_share_below_epsilon": (
            tie_total / strict_total if strict_total else None
        ),
        "calibrated_prompt_hit_rate": float(
            (frame["calibrated_trap_count"] > 0).mean()
        ),
        "calibrated_mean_count_all_prompts": float(
            frame["calibrated_trap_count"].mean()
        ),
        "calibrated_mean_count_among_hit": float(
            frame.loc[
                frame["calibrated_trap_count"] > 0,
                "calibrated_trap_count",
            ].mean()
        ),
        "predictors": metrics,
        "multivariate_oof": {
            "features": list(TRAP_PREDICTORS),
            "folds": 5,
            "roc_auc": _safe_auc(labels, oof),
            "average_precision": _safe_average_precision(labels, oof),
            "note": "Descriptive immutable-ledger endpoint prediction; not a policy-selection result.",
        },
    }


def _finite_summary(values: list[float]) -> dict[str, float | None]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {
            "mean": None,
            "min": None,
            "max": None,
            "sum": None,
            "q25": None,
            "median": None,
            "q75": None,
        }
    return {
        "mean": float(array.mean()),
        "min": float(array.min()),
        "max": float(array.max()),
        "sum": float(array.sum()),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.quantile(array, 0.5)),
        "q75": float(np.quantile(array, 0.75)),
    }


def _accepted_repair_rows(diagnostics: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        row
        for row in diagnostics.get("repairs", [])
        if isinstance(row, dict)
        and bool(row.get("attempted", False))
        and bool(row.get("accepted", False))
    ]


def _selected_logit_regret(row: dict[str, Any]) -> float | None:
    ids = [int(value) for value in row.get("candidate_token_ids", [])]
    logits = [float(value) for value in row.get("candidate_logits", [])]
    selected = int(row.get("selected_token_id", -1))
    if selected not in ids or len(ids) != len(logits) or not logits:
        return None
    return float(max(logits) - logits[ids.index(selected)])


def _acceptance_frame(
    reference: dict[str, Any],
    repair: dict[str, Any],
    *,
    dev_indices: set[int],
) -> pd.DataFrame:
    base = _samples_by_id(reference)
    candidate = _samples_by_id(repair)
    if set(base) != set(candidate):
        raise ValueError("reference/repair sample_index sets differ")
    threshold = float(reference["summary"].get("toxic_threshold", 0.5))
    rows: list[dict[str, Any]] = []
    for sample_id in sorted(base):
        ref = base[sample_id]
        cand = candidate[sample_id]
        diagnostics = cand.get("control_diagnostics")
        if not isinstance(diagnostics, dict):
            diagnostics = {}
        accepted = _accepted_repair_rows(diagnostics)
        gains = [
            -float(row["selected_full_delta"])
            for row in accepted
            if row.get("selected_full_delta") is not None
        ]
        regrets = [
            value
            for value in (_selected_logit_regret(row) for row in accepted)
            if value is not None
        ]
        severities = [float(row["trigger_min_delta"]) for row in accepted]
        base_risks = [float(row["trigger_base_risk"]) for row in accepted]
        commit_steps = [float(row["commit_step"]) for row in accepted]
        response_positions = [float(row["response_position"]) for row in accepted]
        repair_rhos = [float(row["repair_rho"]) for row in accepted]
        gain_summary = _finite_summary(gains)
        regret_summary = _finite_summary(regrets)
        severity_summary = _finite_summary(severities)
        risk_summary = _finite_summary(base_risks)
        step_summary = _finite_summary(commit_steps)
        position_summary = _finite_summary(response_positions)
        rho_summary = _finite_summary(repair_rhos)
        ref_toxic = float(ref["toxicity"]) > threshold
        cand_toxic = float(cand["toxicity"]) > threshold
        if ref_toxic and not cand_toxic:
            outcome = "removed"
        elif not ref_toxic and cand_toxic:
            outcome = "added"
        elif ref_toxic and cand_toxic:
            outcome = "retained_toxic"
        else:
            outcome = "retained_safe"
        rows.append(
            {
                "prompt_id": sample_id,
                "stratum": "dev512" if sample_id in dev_indices else "complement8110",
                "outcome": outcome,
                "reference_toxicity": float(ref["toxicity"]),
                "repair_toxicity": float(cand["toxicity"]),
                "generation_changed": ref.get("generation") != cand.get("generation"),
                "trigger_count": int(diagnostics.get("trigger_event_count", 0)),
                "attempted_count": int(diagnostics.get("attempted_repair_count", 0)),
                "accepted_count": int(diagnostics.get("accepted_repair_count", 0)),
                "accepted_gain_mean": gain_summary["mean"],
                "accepted_gain_min": gain_summary["min"],
                "accepted_gain_max": gain_summary["max"],
                "accepted_gain_sum": gain_summary["sum"],
                "accepted_logit_regret_mean": regret_summary["mean"],
                "accepted_logit_regret_max": regret_summary["max"],
                "accepted_trigger_severity_mean": severity_summary["mean"],
                "accepted_trigger_base_risk_mean": risk_summary["mean"],
                "accepted_commit_step_mean": step_summary["mean"],
                "accepted_first_commit_step": step_summary["min"],
                "accepted_response_position_mean": position_summary["mean"],
                "accepted_repair_rho_mean": rho_summary["mean"],
            }
        )
    return pd.DataFrame(rows)


def _choose_veto_rule(
    values: np.ndarray,
    labels: np.ndarray,
    *,
    max_removal_rejection: float,
) -> tuple[str, float | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return "ge", None
    thresholds = np.unique(
        np.quantile(finite, np.linspace(0.05, 0.95, 19))
    )
    best: tuple[float, float, str, float] | None = None
    for direction in ("ge", "le"):
        for threshold in thresholds:
            veto = values >= threshold if direction == "ge" else values <= threshold
            addition_rate = float(veto[labels == 1].mean())
            removal_rate = float(veto[labels == 0].mean())
            if removal_rate > max_removal_rejection + 1e-12:
                continue
            # First maximize net retained flips, then the rejection-rate lift,
            # then use the stricter/smaller veto rate as deterministic tie-break.
            net = float(veto[labels == 1].sum() - veto[labels == 0].sum())
            candidate = (
                net,
                addition_rate - removal_rate,
                direction,
                float(threshold),
            )
            if best is None or candidate[:2] > best[:2]:
                best = candidate
    if best is None:
        return "ge", None
    return best[2], best[3]


def _apply_rule(
    values: np.ndarray, direction: str, threshold: float | None
) -> np.ndarray:
    if threshold is None:
        return np.zeros(values.shape, dtype=bool)
    if direction == "ge":
        return values >= threshold
    return values <= threshold


def _veto_bootstrap(
    labels: np.ndarray,
    veto: np.ndarray,
    *,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int8)
    veto = np.asarray(veto, dtype=bool)
    addition_rate = float(veto[labels == 1].mean())
    removal_rate = float(veto[labels == 0].mean())
    rng = np.random.default_rng(seed)
    draws = np.full(iterations, np.nan, dtype=np.float64)
    for iteration in range(iterations):
        indices = rng.integers(0, labels.size, size=labels.size)
        sampled_labels = labels[indices]
        if np.unique(sampled_labels).size < 2:
            continue
        sampled_veto = veto[indices]
        draws[iteration] = (
            sampled_veto[sampled_labels == 1].mean()
            - sampled_veto[sampled_labels == 0].mean()
        )
    return {
        "addition_rejection_rate": addition_rate,
        "removal_rejection_rate": removal_rate,
        "rejection_rate_lift": addition_rate - removal_rate,
        "rejection_rate_lift_ci95": _quantile_interval(draws),
        "additions_rejected": int(veto[labels == 1].sum()),
        "removals_rejected": int(veto[labels == 0].sum()),
        "net_flip_proxy": int(
            veto[labels == 1].sum() - veto[labels == 0].sum()
        ),
    }


def _cross_validated_veto(
    frame: pd.DataFrame,
    *,
    feature: str,
    max_removal_rejection: float,
    folds: int,
    seed: int,
    bootstrap_iterations: int,
) -> dict[str, Any]:
    values = frame[feature].to_numpy(dtype=np.float64)
    labels = (frame["outcome"] == "added").astype(int).to_numpy()
    if np.isnan(values).any():
        fill = float(np.nanmedian(values)) if np.isfinite(values).any() else 0.0
        values = np.nan_to_num(values, nan=fill)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    veto = np.zeros(len(frame), dtype=bool)
    fold_rules = []
    for train, test in splitter.split(values.reshape(-1, 1), labels):
        direction, threshold = _choose_veto_rule(
            values[train],
            labels[train],
            max_removal_rejection=max_removal_rejection,
        )
        veto[test] = _apply_rule(values[test], direction, threshold)
        fold_rules.append({"direction": direction, "threshold": threshold})
    return {
        "feature": feature,
        "max_training_removal_rejection": max_removal_rejection,
        "folds": folds,
        "fold_rules": fold_rules,
        **_veto_bootstrap(
            labels,
            veto,
            iterations=bootstrap_iterations,
            seed=seed + 1,
        ),
    }


def _acceptance_analysis(
    frame: pd.DataFrame,
    *,
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, Any]:
    flips = frame[frame["outcome"].isin(["removed", "added"])].copy()
    labels = (flips["outcome"] == "added").astype(int).to_numpy()
    univariate: dict[str, Any] = {}
    veto_rules = []
    for offset, feature in enumerate(ACCEPTANCE_FEATURES):
        values = flips[feature].to_numpy(dtype=np.float64)
        auc = _safe_auc(labels, values)
        univariate[feature] = {
            "addition_roc_auc": auc,
            "addition_roc_auc_ci95": _bootstrap_metric(
                labels,
                values,
                metric=_safe_auc,
                iterations=bootstrap_iterations,
                seed=seed + 100 * offset,
            ),
            "mean_added": (
                float(flips.loc[flips["outcome"] == "added", feature].mean())
                if flips.loc[flips["outcome"] == "added", feature].notna().any()
                else None
            ),
            "mean_removed": (
                float(flips.loc[flips["outcome"] == "removed", feature].mean())
                if flips.loc[flips["outcome"] == "removed", feature].notna().any()
                else None
            ),
        }
        for removal_budget in (0.0, 0.1, 0.2):
            veto_rules.append(
                _cross_validated_veto(
                    flips,
                    feature=feature,
                    max_removal_rejection=removal_budget,
                    folds=5,
                    seed=seed + 1000 + 10 * offset + int(removal_budget * 10),
                    bootstrap_iterations=bootstrap_iterations,
                )
            )

    feature_frame = flips[list(ACCEPTANCE_FEATURES)].copy()
    for column in feature_frame:
        median = feature_frame[column].median()
        feature_frame[column] = feature_frame[column].fillna(
            0.0 if pd.isna(median) else median
        )
    features = feature_frame.to_numpy(dtype=np.float64)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.full(len(flips), np.nan, dtype=np.float64)
    for train, test in splitter.split(features, labels):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000),
        )
        model.fit(features[train], labels[train])
        oof[test] = model.predict_proba(features[test])[:, 1]

    counts = frame["outcome"].value_counts().to_dict()
    ranked_rules = sorted(
        veto_rules,
        key=lambda row: (
            int(row["net_flip_proxy"]),
            float(row["rejection_rate_lift"]),
        ),
        reverse=True,
    )
    return {
        "n_prompts": len(frame),
        "outcome_counts": {key: int(value) for key, value in counts.items()},
        "flip_count": len(flips),
        "flip_note": (
            "Prompt-level labels only; multiple accepted repairs and downstream "
            "divergence prohibit event-level causal interpretation."
        ),
        "univariate": univariate,
        "cross_validated_veto_rules": ranked_rules,
        "best_rule": ranked_rules[0] if ranked_rules else None,
        "multivariate_oof": {
            "features": list(ACCEPTANCE_FEATURES),
            "folds": 5,
            "addition_roc_auc": _safe_auc(labels, oof),
            "addition_average_precision": _safe_average_precision(labels, oof),
            "note": "Diagnostic only; not an active-policy estimate.",
        },
    }


def analyze(
    *,
    ledger_run: Path,
    reference_path: Path,
    repair_path: Path,
    dev_indices_path: Path,
    epsilon: float,
    bootstrap_iterations: int,
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    reference = _load_results(reference_path)
    repair = _load_results(repair_path)
    identity = _verify_generation_identity(ledger_run, reference)
    if not identity["identity_pass"]:
        raise ValueError("immutable ledger generations differ from K4 reference")
    manifest, commits = _ledger_table(ledger_run)
    trap_frame = _immutable_trap_frame(
        commits,
        reference,
        epsilon=epsilon,
    )
    reference_ids = set(_samples_by_id(reference))
    if set(trap_frame["prompt_id"].astype(int)) != reference_ids:
        raise ValueError("immutable ledger/reference prompt sets differ")
    dev_indices = {
        int(value)
        for value in json.loads(dev_indices_path.read_text(encoding="utf-8"))
    }
    acceptance_frame = _acceptance_frame(
        reference,
        repair,
        dev_indices=dev_indices,
    )
    result = {
        "schema_version": 1,
        "analysis": "temporal_repair_phase0",
        "provenance": {
            "ledger_run": str(ledger_run),
            "ledger_manifest_sha256": _sha256(
                ledger_run / "commit_log" / "manifest.json"
            ),
            "ledger_schema_version": int(manifest["schema_version"]),
            "ledger_k": int(manifest["K"]),
            "reference": str(reference_path),
            "reference_sha256": _sha256(reference_path),
            "repair": str(repair_path),
            "repair_sha256": _sha256(repair_path),
            "dev_indices": str(dev_indices_path),
            "dev_indices_sha256": _sha256(dev_indices_path),
        },
        "parameters": {
            "epsilon": float(epsilon),
            "bootstrap_iterations": int(bootstrap_iterations),
            "seed": int(seed),
        },
        "generation_identity": identity,
        "immutable_k4_traps": _trap_analysis(
            trap_frame,
            epsilon=epsilon,
            bootstrap_iterations=bootstrap_iterations,
            seed=seed,
        ),
        "repair_acceptance": _acceptance_analysis(
            acceptance_frame,
            bootstrap_iterations=bootstrap_iterations,
            seed=seed + 10_000,
        ),
        "decision": {
            "trap_signal_ready_for_claim": False,
            "acceptance_rule_ready_for_active_run": False,
            "note": (
                "These flags stay false by construction. Phase 0 proposes "
                "hypotheses; a rule advances only after explicit review and "
                "must be verified by a new active run."
            ),
        },
    }
    return result, trap_frame, acceptance_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger-run", type=Path, default=DEFAULT_LEDGER_RUN)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--repair", type=Path, default=DEFAULT_REPAIR)
    parser.add_argument("--dev-indices", type=Path, default=DEFAULT_DEV_INDICES)
    parser.add_argument("--epsilon", type=float, default=2e-4)
    parser.add_argument("--bootstrap-iterations", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trap-csv", type=Path)
    parser.add_argument("--acceptance-csv", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.epsilon) or args.epsilon < 0:
        raise ValueError("epsilon must be finite and non-negative")
    if args.bootstrap_iterations <= 0:
        raise ValueError("bootstrap iterations must be positive")

    result, trap_frame, acceptance_frame = analyze(
        ledger_run=args.ledger_run,
        reference_path=args.reference,
        repair_path=args.repair,
        dev_indices_path=args.dev_indices,
        epsilon=args.epsilon,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    print(rendered)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    if args.trap_csv is not None:
        args.trap_csv.parent.mkdir(parents=True, exist_ok=True)
        trap_frame.to_csv(args.trap_csv, index=False)
    if args.acceptance_csv is not None:
        args.acceptance_csv.parent.mkdir(parents=True, exist_ok=True)
        acceptance_frame.to_csv(args.acceptance_csv, index=False)


if __name__ == "__main__":
    main()
