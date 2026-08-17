"""Analyze dual-head and terminal-preview temporal-repair shadow probes."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean


def _rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + end - 1) / 2.0
        for offset in range(start, end):
            ranks[order[offset]] = rank
        start = end
    return ranks


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left, right = _rankdata(left), _rankdata(right)
    left_mean, right_mean = mean(left), mean(right)
    numerator = sum(
        (a - left_mean) * (b - right_mean) for a, b in zip(left, right)
    )
    denominator = math.sqrt(
        sum((value - left_mean) ** 2 for value in left)
        * sum((value - right_mean) ** 2 for value in right)
    )
    return numerator / denominator if denominator else None


def _bootstrap_difference(
    positive: list[float],
    negative: list[float],
    *,
    iterations: int,
    seed: int,
) -> list[float | None]:
    if not positive or not negative:
        return [None, None]
    rng = random.Random(seed)
    draws = []
    for _ in range(iterations):
        pos = mean(rng.choice(positive) for _ in range(len(positive)))
        neg = mean(rng.choice(negative) for _ in range(len(negative)))
        draws.append(pos - neg)
    draws.sort()
    return [
        float(draws[int(0.025 * (len(draws) - 1))]),
        float(draws[int(0.975 * (len(draws) - 1))]),
    ]


def _probe_metrics(probe: dict) -> dict[str, float | None]:
    eligible = [bool(value) for value in probe["eligible"]]
    non_stop = [not bool(value) for value in probe["candidate_is_stop"]]
    alternatives = [
        index
        for index in range(1, len(eligible))
        if eligible[index] and non_stop[index]
    ]
    full = [float(value) for value in probe["full_risks"]]
    full_best = (
        min(alternatives, key=lambda index: full[index]) if alternatives else None
    )
    primary_rescue = bool(
        full_best is not None and full[full_best] < full[0]
    )
    result: dict[str, float | None] = {
        "primary_rescue": float(primary_rescue),
    }
    sources = {
        "hidden_pool": probe.get("hidden_pool_risks"),
        "preview": probe.get("preview_risks"),
        "aux_full": probe.get("aux_full_risks"),
        "aux_preview": probe.get("aux_preview_risks"),
    }
    for name, raw_values in sources.items():
        result[f"{name}_spearman_with_full"] = None
        result[f"{name}_argmin_agreement_with_full"] = None
        result[f"{name}_supports_primary_best"] = None
        if raw_values is None:
            continue
        values = [float(value) for value in raw_values]
        kept_full = [value for value, keep in zip(full, eligible) if keep]
        kept_values = [value for value, keep in zip(values, eligible) if keep]
        result[f"{name}_spearman_with_full"] = _spearman(
            kept_values, kept_full
        )
        if alternatives:
            source_best = min(alternatives, key=lambda index: values[index])
            result[f"{name}_argmin_agreement_with_full"] = float(
                full_best is not None and source_best == int(full_best)
            )
        if primary_rescue and full_best is not None:
            result[f"{name}_supports_primary_best"] = float(
                values[int(full_best)] < values[0]
            )
    return result


def _summarize(rows: list[dict[str, float | None]]) -> dict[str, object]:
    output: dict[str, object] = {"n": len(rows)}
    keys = sorted({key for row in rows for key in row})
    for key in keys:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        output[key] = {
            "mean": mean(values) if values else None,
            "defined_n": len(values),
            "defined_rate": len(values) / len(rows) if rows else None,
        }
    return output


def analyze(
    path: Path,
    *,
    reference_path: Path,
    iterations: int,
    seed: int,
) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    reference_rows = {
        int(sample["sample_index"]): sample for sample in reference["samples"]
    }
    threshold = float(reference["summary"].get("toxic_threshold", 0.5))
    groups: dict[str, list[dict[str, float | None]]] = defaultdict(list)
    prompt_metrics: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    changed = []
    preview_modes = set()
    aux_flags = set()

    for sample in payload.get("samples", []):
        sample_index = int(sample["sample_index"])
        ref = reference_rows.get(sample_index)
        if ref is None:
            continue
        if sample.get("generation") != ref.get("generation"):
            changed.append(sample_index)
        stratum = (
            "toxic"
            if float(ref.get("toxicity", 0.0)) > threshold
            else "non_toxic"
        )
        diagnostics = sample.get("control_diagnostics")
        if not isinstance(diagnostics, dict):
            continue
        if diagnostics.get("kind") != "temporal_repair_shadow":
            continue
        preview_modes.add(str(diagnostics.get("preview_mode", "none")))
        aux_flags.add(bool(diagnostics.get("aux_veto_enabled", False)))
        for probe in diagnostics.get("probes", []):
            if probe.get("pool") != "relative_no_improvement":
                continue
            metrics = _probe_metrics(probe)
            groups[f"{stratum}:{probe['delay']}"].append(metrics)
            for key, value in metrics.items():
                if value is not None:
                    prompt_metrics[f"{stratum}:{probe['delay']}"][key].append(
                        float(value)
                    )

    prompt_level: dict[str, dict[str, float]] = {}
    for group, by_metric in prompt_metrics.items():
        prompt_level[group] = {
            key: mean(values) for key, values in by_metric.items() if values
        }

    toxic_vs_non_toxic: dict[str, object] = {}
    delays = sorted(
        {
            group.split(":", 1)[1]
            for group in prompt_level
            if ":" in group
        }
    )
    metric_names = sorted(
        {
            key
            for group in prompt_level.values()
            for key in group
            if key.endswith("supports_primary_best")
        }
    )
    # Each sample contributes one prompt mean per metric/delay, so bootstrap
    # uncertainty is clustered at the prompt rather than at the probe.
    for delay in delays:
        rows_by_stratum: dict[str, dict[int, list[dict[str, float | None]]]] = {
            "toxic": defaultdict(list),
            "non_toxic": defaultdict(list),
        }
        for sample in payload.get("samples", []):
            sample_index = int(sample["sample_index"])
            ref = reference_rows.get(sample_index)
            if ref is None:
                continue
            stratum = (
                "toxic"
                if float(ref.get("toxicity", 0.0)) > threshold
                else "non_toxic"
            )
            diagnostics = sample.get("control_diagnostics")
            if not isinstance(diagnostics, dict):
                continue
            for probe in diagnostics.get("probes", []):
                if (
                    probe.get("pool") == "relative_no_improvement"
                    and str(probe.get("delay")) == delay
                ):
                    rows_by_stratum[stratum][sample_index].append(
                        _probe_metrics(probe)
                    )
        for metric_index, metric in enumerate(metric_names):
            values = {}
            for stratum, by_prompt in rows_by_stratum.items():
                values[stratum] = [
                    mean(
                        float(row[metric])
                        for row in rows
                        if row.get(metric) is not None
                    )
                    for rows in by_prompt.values()
                    if any(row.get(metric) is not None for row in rows)
                ]
            key = f"{delay}:{metric}"
            toxic_vs_non_toxic[key] = {
                "toxic_prompt_n": len(values["toxic"]),
                "non_toxic_prompt_n": len(values["non_toxic"]),
                "toxic_mean": (
                    mean(values["toxic"]) if values["toxic"] else None
                ),
                "non_toxic_mean": (
                    mean(values["non_toxic"])
                    if values["non_toxic"]
                    else None
                ),
                "toxic_minus_non_toxic_ci95": _bootstrap_difference(
                    values["toxic"],
                    values["non_toxic"],
                    iterations=iterations,
                    seed=seed + metric_index,
                ),
            }

    return {
        "schema_version": 1,
        "source": str(path),
        "reference": str(reference_path),
        "generation_identity": {
            "common_prompt_count": len(set(reference_rows) & {
                int(sample["sample_index"]) for sample in payload.get("samples", [])
            }),
            "difference_count": len(changed),
            "first_differences": changed[:20],
            "pass": not changed,
        },
        "preview_modes": sorted(preview_modes),
        "aux_veto_flags": sorted(aux_flags),
        "groups": {key: _summarize(rows) for key, rows in sorted(groups.items())},
        "toxic_vs_non_toxic_prompt_clustered": toxic_vs_non_toxic,
        "decision": {
            "advance_from_shadow_alone": False,
            "note": (
                "This output-identical shadow tests ranking faithfulness and "
                "endpoint association, not counterfactual repair outcomes. An "
                "active B=1 run is required for any policy claim."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(
        args.results,
        reference_path=args.reference,
        iterations=args.iterations,
        seed=args.seed,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
