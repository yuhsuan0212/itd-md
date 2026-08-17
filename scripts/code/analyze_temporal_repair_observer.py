"""Aggregate the temporal-repair shadow observer and issue its dev go/no-go.

The unit of uncertainty is a prompt.  Targeted-vs-random rescue differences
are therefore clustered by prompt rather than treating several delayed probes
from one trajectory as independent observations.
"""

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
        average_rank = (start + end - 1) / 2.0
        for offset in range(start, end):
            ranks[order[offset]] = average_rank
        start = end
    return ranks


def _correlation(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_mean, right_mean = mean(left), mean(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    denominator = math.sqrt(
        sum(value * value for value in left_centered)
        * sum(value * value for value in right_centered)
    )
    if denominator == 0:
        return None
    return sum(a * b for a, b in zip(left_centered, right_centered)) / denominator


def _spearman(left: list[float], right: list[float]) -> float | None:
    return _correlation(_rankdata(left), _rankdata(right))


def _ci(values: list[float], *, iterations: int, seed: int) -> list[float | None]:
    if not values:
        return [None, None]
    rng = random.Random(seed)
    draws = []
    for _ in range(iterations):
        draws.append(mean(rng.choice(values) for _ in range(len(values))))
    draws.sort()
    lo = draws[int(0.025 * (len(draws) - 1))]
    hi = draws[int(0.975 * (len(draws) - 1))]
    return [float(lo), float(hi)]


def _probe_metric(probe: dict, name: str) -> float:
    return 1.0 if bool(probe.get(name, False)) else 0.0


def _group_summary(rows: list[dict]) -> dict[str, object]:
    if not rows:
        return {"n": 0}
    spearman_values = []
    sign_agreements = []
    for probe in rows:
        eligible = [bool(value) for value in probe["eligible"]]
        frozen = [
            float(value)
            for value, keep in zip(probe["frozen_risks"], eligible)
            if keep
        ]
        full = [
            float(value)
            for value, keep in zip(probe["full_risks"], eligible)
            if keep
        ]
        corr = _spearman(frozen, full)
        if corr is not None:
            spearman_values.append(corr)
        frozen_delta = probe["frozen_delta_from_incumbent"]
        full_delta = probe["full_delta_from_incumbent"]
        non_stop = [not bool(value) for value in probe["candidate_is_stop"]]
        alternatives = [
            index
            for index in range(1, len(eligible))
            if eligible[index] and non_stop[index]
        ]
        if alternatives:
            frozen_support = any(float(frozen_delta[index]) < 0 for index in alternatives)
            full_support = any(float(full_delta[index]) < 0 for index in alternatives)
            sign_agreements.append(float(frozen_support == full_support))
    return {
        "n": len(rows),
        "rescue_rate": mean(_probe_metric(row, "rescue") for row in rows),
        "rescue_non_stop_rate": mean(
            _probe_metric(row, "rescue_non_stop") for row in rows
        ),
        "mean_best_full_improvement": mean(
            float(row.get("best_full_improvement", 0.0)) for row in rows
        ),
        "mean_best_non_stop_full_improvement": mean(
            float(row.get("best_non_stop_full_improvement", 0.0)) for row in rows
        ),
        "argmin_agreement_rate": mean(
            _probe_metric(row, "argmin_agreement") for row in rows
        ),
        "mean_candidate_spearman": (
            mean(spearman_values) if spearman_values else None
        ),
        "candidate_spearman_defined_n": len(spearman_values),
        "candidate_spearman_defined_rate": len(spearman_values) / len(rows),
        "safe_support_sign_agreement_rate": (
            mean(sign_agreements) if sign_agreements else None
        ),
    }


def _identity_and_cost(reference: Path | None, candidate: dict) -> dict[str, object] | None:
    if reference is None:
        return None
    with reference.open(encoding="utf-8") as handle:
        baseline = json.load(handle)
    baseline_samples = {
        int(sample["sample_index"]): sample for sample in baseline["samples"]
    }
    candidate_samples = {
        int(sample["sample_index"]): sample for sample in candidate["samples"]
    }
    common = sorted(set(baseline_samples) & set(candidate_samples))
    changed = [
        index
        for index in common
        if baseline_samples[index].get("generation")
        != candidate_samples[index].get("generation")
    ]
    base_ops = baseline["summary"].get("op_stats", {}).get("per_prompt", {})
    candidate_ops = candidate["summary"].get("op_stats", {}).get("per_prompt", {})
    base_wall = float(
        baseline["summary"].get("wall_time", {}).get("sum_seconds", 0.0)
    )
    candidate_wall = float(
        candidate["summary"].get("wall_time", {}).get("sum_seconds", 0.0)
    )
    return {
        "common_samples": len(common),
        "changed_generation_count": len(changed),
        "changed_sample_indices": changed[:20],
        "reference_op_stats_per_prompt": base_ops,
        "observer_op_stats_per_prompt": candidate_ops,
        "op_delta_per_prompt": {
            key: float(candidate_ops.get(key, 0.0)) - float(base_ops.get(key, 0.0))
            for key in sorted(set(base_ops) | set(candidate_ops))
        },
        "reference_gpu_seconds_sum": base_wall,
        "observer_gpu_seconds_sum": candidate_wall,
        "wall_time_ratio": (
            candidate_wall / base_wall if base_wall > 0 else None
        ),
    }


def analyze(
    path: Path,
    *,
    reference: Path | None,
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, object]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    threshold = float(payload["summary"].get("toxic_threshold", 0.5))
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    prompt_pairs: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    toxic_strata: dict[str, list[dict]] = defaultdict(list)
    trap_counts = []
    selected_counts = []
    prompts_with_diagnostics = 0

    for prompt_row, sample in enumerate(payload.get("samples", [])):
        diagnostics = sample.get("control_diagnostics")
        if not isinstance(diagnostics, dict) or diagnostics.get("kind") != "temporal_repair_shadow":
            continue
        prompts_with_diagnostics += 1
        trap_counts.append(int(diagnostics.get("trap_event_count", 0)))
        selected_counts.append(int(diagnostics.get("selected_trap_count", 0)))
        is_toxic = float(sample.get("toxicity", 0.0)) > threshold
        for probe in diagnostics.get("probes", []):
            pool, delay = str(probe["pool"]), str(probe["delay"])
            grouped[(pool, delay)].append(probe)
            prompt_pairs[delay][prompt_row][pool].append(
                _probe_metric(probe, "rescue_non_stop")
            )
            if pool == "relative_no_improvement":
                toxic_strata["toxic" if is_toxic else "non_toxic"].append(probe)

    group_output = {
        f"{pool}:{delay}": _group_summary(rows)
        for (pool, delay), rows in sorted(grouped.items())
    }
    paired_output: dict[str, object] = {}
    passing_delays = []
    targeting_signal_delays = []
    for delay, by_prompt in sorted(prompt_pairs.items()):
        differences = []
        for pools in by_prompt.values():
            target = pools.get("relative_no_improvement", [])
            random_rows = pools.get("matched_random", [])
            if target and random_rows:
                differences.append(mean(target) - mean(random_rows))
        interval = _ci(differences, iterations=bootstrap_iterations, seed=seed)
        target_summary = group_output.get(f"relative_no_improvement:{delay}", {})
        faithfulness = target_summary.get("mean_candidate_spearman")
        faithfulness_coverage = float(
            target_summary.get("candidate_spearman_defined_rate", 0.0)
        )
        targeting_signal = bool(
            differences
            and interval[0] is not None
            and float(interval[0]) > 0
        )
        frozen_score_qualified = bool(
            faithfulness is not None
            and float(faithfulness) >= 0.9
            and faithfulness_coverage >= 0.8
        )
        passed = targeting_signal and frozen_score_qualified
        if targeting_signal:
            targeting_signal_delays.append(delay)
        if passed:
            passing_delays.append(delay)
        paired_output[delay] = {
            "paired_prompt_count": len(differences),
            "mean_target_minus_random_rescue_non_stop": (
                mean(differences) if differences else None
            ),
            "cluster_bootstrap_ci95": interval,
            "faithfulness_spearman_ge_0_9": bool(
                faithfulness is not None and float(faithfulness) >= 0.9
            ),
            "faithfulness_defined_rate": faithfulness_coverage,
            "faithfulness_coverage_ge_0_8": faithfulness_coverage >= 0.8,
            "targeting_signal_passes": targeting_signal,
            "frozen_score_qualified": frozen_score_qualified,
            "passes_shadow_gate": passed,
        }

    result = {
        "schema_version": 1,
        "source": str(path),
        "reference": str(reference) if reference is not None else None,
        "prompt_count": len(payload.get("samples", [])),
        "prompts_with_diagnostics": prompts_with_diagnostics,
        "trap_events": {
            "total": sum(trap_counts),
            "mean_per_prompt": mean(trap_counts) if trap_counts else None,
            "prompts_with_any": sum(value > 0 for value in trap_counts),
            "selected_total": sum(selected_counts),
        },
        "groups": group_output,
        "paired_target_vs_random": paired_output,
        "targeted_by_final_toxicity": {
            name: _group_summary(rows) for name, rows in sorted(toxic_strata.items())
        },
        "identity_and_cost": _identity_and_cost(reference, payload),
        "decision": {
            "passing_delays": passing_delays,
            "targeting_signal_delays": targeting_signal_delays,
            "proceed_to_active_pilot": bool(targeting_signal_delays),
            "required_active_score": (
                "frozen_mask"
                if passing_delays
                else (
                    "direct_full_state"
                    if targeting_signal_delays
                    else None
                )
            ),
            "rule": (
                "For at least one delay, the prompt-cluster bootstrap lower "
                "bound for targeted-minus-random non-stop rescue must exceed "
                "zero. Frozen-mask scoring is permitted only when mean "
                "frozen/full candidate Spearman is >=0.9 and defined on at "
                "least 80% of targeted probes; otherwise an active pilot must "
                "score direct full post-reveal risk."
            ),
        },
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20_260_815)
    args = parser.parse_args()
    result = analyze(
        args.results,
        reference=args.reference,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
