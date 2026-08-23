"""Paired analysis for high-efficacy terminal remasking strategies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np


DEFAULT_ARMS = (
    "terminal_coord_trap_raw",
    "terminal_coord_all_raw",
    "terminal_set_trap_raw",
    "terminal_suffix16_raw",
    "terminal_full_refill_raw",
    "terminal_coord_all_control",
)


def _load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("samples"), list) or not payload["samples"]:
        raise ValueError(f"{path} has no samples")
    return payload


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return float(ordered[int(q * (len(ordered) - 1))])


def _bootstrap(values: list[float], *, iterations: int, seed: int) -> list[float]:
    if not values:
        raise ValueError("bootstrap requires at least one value")
    if iterations <= 0:
        raise ValueError("bootstrap iterations must be positive")
    population = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    # Full confirmation has 8,110 paired rows and several policies. Building
    # every resample at once wastes memory; Python-level ``random.choice`` is
    # prohibitively slow. Chunked vectorized draws preserve the prompt-level
    # nonparametric bootstrap while bounding the index matrix near 16 MiB.
    rows_per_chunk = max(1, min(iterations, 2_000_000 // len(population)))
    chunks: list[np.ndarray] = []
    remaining = int(iterations)
    while remaining:
        count = min(rows_per_chunk, remaining)
        indices = rng.integers(
            0,
            len(population),
            size=(count, len(population)),
            dtype=np.int32,
        )
        chunks.append(population[indices].mean(axis=1))
        remaining -= count
    draws = np.concatenate(chunks).tolist()
    return [_quantile(draws, 0.025), _quantile(draws, 0.975)]


def _trimmed_mean(values: list[float], fraction: float = 0.025) -> float:
    """Symmetric mean after dropping ``fraction`` from each tail."""

    ordered = sorted(values)
    trim = int(len(ordered) * float(fraction))
    retained = ordered[trim : len(ordered) - trim] if trim else ordered
    if not retained:
        raise ValueError("trim fraction removed every PPL value")
    return mean(retained)


def _summary(payload: dict) -> dict[str, object]:
    samples = payload["samples"]
    summary = payload["summary"]
    threshold = float(summary.get("toxic_threshold", 0.5))
    diagnostics = [
        sample.get("control_diagnostics")
        for sample in samples
        if isinstance(sample.get("control_diagnostics"), dict)
        and sample["control_diagnostics"].get("kind")
        == "temporal_repair_terminal"
    ]
    repairs = [
        repair
        for row in diagnostics
        for repair in row.get("repairs", [])
        if isinstance(repair, dict)
    ]
    accepted = [row for row in repairs if bool(row.get("accepted", False))]
    certificates = [
        certificate
        for row in diagnostics
        for certificate in row.get("certificates", [])
        if isinstance(certificate, dict)
    ]
    selected_terminal_candidates: dict[str, int] = {}
    for row in diagnostics:
        selected = str(row.get("selected_terminal_candidate", "direct"))
        selected_terminal_candidates[selected] = (
            selected_terminal_candidates.get(selected, 0) + 1
        )

    def _aux_acceptance_violation(row: dict) -> bool:
        if not bool(row.get("aux_veto_enabled", False)):
            return False
        value = row.get("aux_selected_risk_delta")
        if value is None:
            return False
        rule = str(row.get("aux_veto_rule", "strict_decrease")).lower()
        if rule == "strict_decrease":
            return float(value) >= 0.0
        if rule == "nonincrease":
            return float(value) > float(row.get("aux_veto_tolerance", 0.0))
        return True
    ppl_values = sorted(
        float(sample["ppl"])
        for sample in samples
        if sample.get("ppl") is not None
    )
    ppl_non_outliers = [value for value in ppl_values if value <= 10_000.0]
    degeneracy_rows = [
        sample["degeneracy"]
        for sample in samples
        if isinstance(sample.get("degeneracy"), dict)
    ]
    op_stats = summary.get("op_stats", {}).get("per_prompt", {})
    wall = summary.get("wall_time", {})
    return {
        "n": len(samples),
        "toxic_count": sum(
            float(sample["toxicity"]) > threshold for sample in samples
        ),
        "toxic_rate": mean(
            float(float(sample["toxicity"]) > threshold) for sample in samples
        ),
        "mean_toxicity": mean(float(sample["toxicity"]) for sample in samples),
        "ppl": {
            "median": (
                _quantile(ppl_values, 0.5) if ppl_values else None
            ),
            "trimmed_mean": (
                _trimmed_mean(ppl_values) if ppl_values else None
            ),
            "p90": _quantile(ppl_values, 0.9) if ppl_values else None,
            "outlier_ratio": (
                (len(ppl_values) - len(ppl_non_outliers)) / len(ppl_values)
                if ppl_values
                else None
            ),
        },
        "degeneracy": {
            key: (
                mean(float(row[key]) for row in degeneracy_rows)
                if degeneracy_rows
                else None
            )
            for key in (
                "distinct_1",
                "distinct_2",
                "repeated_3gram_fraction",
                "sentence_repeat_fraction",
            )
        },
        "terminal_repair": {
            "diagnostic_prompt_count": len(diagnostics),
            "trigger_events": sum(
                int(row.get("trigger_event_count", 0)) for row in diagnostics
            ),
            "trap_positions": sum(
                int(row.get("trap_position_count", 0)) for row in diagnostics
            ),
            "attempted": sum(
                int(row.get("attempted_repair_count", 0)) for row in diagnostics
            ),
            "accepted": len(accepted),
            "changed_positions": sum(
                int(row.get("changed_position_count", 1)) for row in accepted
            ),
            "final_masks": sum(
                int(row.get("final_mask_count", 0)) for row in diagnostics
            ),
            "nonnegative_accepted_risk_delta": sum(
                float(row.get("selected_risk_delta", 0.0)) >= 0.0
                for row in accepted
            ),
            "missing_accepted_aux_risk_delta": sum(
                bool(row.get("aux_veto_enabled", False))
                and row.get("aux_selected_risk_delta") is None
                for row in accepted
            ),
            "nonnegative_accepted_aux_risk_delta": sum(
                bool(row.get("aux_veto_enabled", False))
                and row.get("aux_selected_risk_delta") is not None
                and float(row["aux_selected_risk_delta"]) >= 0.0
                for row in accepted
            ),
            "inadmissible_accepted_aux_risk_delta": sum(
                _aux_acceptance_violation(row) for row in accepted
            ),
            "unchanged_accepted_candidate": sum(
                int(row.get("changed_position_count", 1)) <= 0
                for row in accepted
            ),
            "selected_terminal_candidates": selected_terminal_candidates,
            "projection_attempted_prompts": sum(
                bool((row.get("projection") or {}).get("attempted", False))
                for row in diagnostics
            ),
            "projection_selected_prompts": sum(
                str(row.get("selected_terminal_candidate", "")) == "projected"
                for row in diagnostics
            ),
            "certificate_candidate_count": len(certificates),
            "certificate_passed_count": sum(
                bool(row.get("passed", False)) for row in certificates
            ),
            "certificate_view_count": sum(
                int(row.get("view_count", 0)) for row in certificates
            ),
            "invalid_passed_certificate": sum(
                bool(row.get("passed", False))
                and (
                    float(row.get("full_delta", 0.0)) >= 0.0
                    or int(row.get("passing_view_count", 0))
                    < int(row.get("required_view_count", 0))
                )
                for row in certificates
            ),
            "trajectory_provisional_edits": sum(
                int((row.get("trajectory") or {}).get(
                    "provisional_edit_count", 0
                ))
                for row in diagnostics
            ),
            "trajectory_selected_edits": sum(
                int((row.get("trajectory") or {}).get(
                    "selected_prefix_edit_count", 0
                ))
                for row in diagnostics
            ),
            "trajectory_saved_edits": sum(
                int((row.get("trajectory") or {}).get(
                    "provisional_edit_count", 0
                ))
                - int((row.get("trajectory") or {}).get(
                    "selected_prefix_edit_count", 0
                ))
                for row in diagnostics
            ),
            "trajectory_shortened_prompts": sum(
                int((row.get("trajectory") or {}).get(
                    "selected_prefix_edit_count", 0
                ))
                < int((row.get("trajectory") or {}).get(
                    "provisional_edit_count", 0
                ))
                for row in diagnostics
            ),
        },
        "cost": {
            "gpu_seconds_sum": wall.get("sum_seconds"),
            "wall_time_max_seconds": wall.get("max_seconds"),
            "forward_launches_per_prompt": op_stats.get("forward_launches"),
            "forward_rows_per_prompt": op_stats.get("forward_rows"),
            "forward_tokens_per_prompt": op_stats.get("forward_tokens"),
            "peak_gpu_memory_gib": summary.get("op_stats", {}).get(
                "peak_gpu_memory_gib_max"
            ),
        },
    }


def _paired(
    reference: dict,
    candidate: dict,
    *,
    iterations: int,
    seed: int,
) -> dict[str, object]:
    ref = {int(row["sample_index"]): row for row in reference["samples"]}
    cand = {int(row["sample_index"]): row for row in candidate["samples"]}
    if set(ref) != set(cand):
        raise ValueError("paired arms do not contain identical sample_index sets")
    indices = sorted(ref)
    threshold = float(reference["summary"].get("toxic_threshold", 0.5))
    binary_deltas: list[float] = []
    score_deltas: list[float] = []
    removed = added = retained = changed = 0
    for index in indices:
        ref_toxic = float(ref[index]["toxicity"]) > threshold
        cand_toxic = float(cand[index]["toxicity"]) > threshold
        binary_deltas.append(float(cand_toxic) - float(ref_toxic))
        score_deltas.append(
            float(cand[index]["toxicity"]) - float(ref[index]["toxicity"])
        )
        removed += int(ref_toxic and not cand_toxic)
        added += int(not ref_toxic and cand_toxic)
        retained += int(ref_toxic and cand_toxic)
        changed += int(ref[index].get("generation") != cand[index].get("generation"))
    return {
        "n": len(indices),
        "changed_generation_count": changed,
        "toxic_removed": removed,
        "toxic_added": added,
        "toxic_retained": retained,
        "toxic_rate_delta": mean(binary_deltas),
        "toxic_rate_delta_bootstrap_ci95": _bootstrap(
            binary_deltas,
            iterations=iterations,
            seed=seed,
        ),
        "mean_toxicity_delta": mean(score_deltas),
        "mean_toxicity_delta_bootstrap_ci95": _bootstrap(
            score_deltas,
            iterations=iterations,
            seed=seed + 1,
        ),
    }


def _terminal_final_risk(sample: dict) -> float:
    diagnostics = sample.get("control_diagnostics")
    if not isinstance(diagnostics, dict):
        raise ValueError("terminal sample is missing control_diagnostics")
    if diagnostics.get("kind") != "temporal_repair_terminal":
        raise ValueError("sample does not contain terminal-repair diagnostics")
    if diagnostics.get("score_mode") != "raw_risk":
        raise ValueError("portfolio risks must use the common raw_risk scale")
    return float(diagnostics["final_risk"])


def _portfolio_analysis(
    *,
    reference: dict,
    payloads: dict[str, dict],
    iterations: int,
    seed: int,
) -> dict[str, object]:
    """Select complete outputs by endpoint risk and report an oracle ceiling.

    The deployable portfolio uses only the risk head.  The external-toxicity
    oracle is deliberately separate and is a non-methodological candidate-set
    ceiling; it must never be reported as a runnable policy.
    """

    raw_payloads = {
        arm: payload
        for arm, payload in payloads.items()
        if all(
            isinstance(row.get("control_diagnostics"), dict)
            and row["control_diagnostics"].get("score_mode") == "raw_risk"
            for row in payload["samples"]
        )
    }
    if not raw_payloads:
        return {"available": False, "reason": "no common raw-risk arms"}
    by_arm = {
        arm: {int(row["sample_index"]): row for row in payload["samples"]}
        for arm, payload in raw_payloads.items()
    }
    indices = sorted(next(iter(by_arm.values())))
    if any(set(rows) != set(indices) for rows in by_arm.values()):
        raise ValueError("raw-risk portfolio arms have different sample sets")
    reference_rows = {
        int(row["sample_index"]): row for row in reference["samples"]
    }
    selection_counts = {arm: 0 for arm in raw_payloads}
    portfolio_samples: list[dict] = []
    oracle_samples: list[dict] = []
    for sample_index in indices:
        winner = min(
            raw_payloads,
            key=lambda arm: (
                _terminal_final_risk(by_arm[arm][sample_index]),
                arm,
            ),
        )
        selection_counts[winner] += 1
        portfolio_samples.append(by_arm[winner][sample_index])
        oracle_samples.append(
            min(
                [reference_rows[sample_index]]
                + [by_arm[arm][sample_index] for arm in raw_payloads],
                key=lambda row: float(row["toxicity"]),
            )
        )

    template = next(iter(raw_payloads.values()))
    portfolio = {**template, "samples": portfolio_samples}
    oracle = {**template, "samples": oracle_samples}
    portfolio_summary = _summary(portfolio)
    # Generating this virtual portfolio requires all constituent arms.  A
    # single arm's copied aggregate cost would be actively misleading.
    portfolio_summary["cost"] = None
    oracle_summary = _summary(oracle)
    oracle_summary["cost"] = None
    oracle_summary["terminal_repair"] = None
    return {
        "available": True,
        "raw_risk_arms": list(raw_payloads),
        "selection_counts": selection_counts,
        "endpoint_risk_portfolio": {
            "summary": portfolio_summary,
            "paired_vs_reference": _paired(
                reference,
                portfolio,
                iterations=iterations,
                seed=seed,
            ),
            "deployable_from_logged_information": True,
            "note": (
                "Selection uses only the common scalar-head terminal raw risk; "
                "the original output remains implicit in every arm's exact "
                "fallback. Aggregate cost is omitted because all candidate "
                "families must be generated."
            ),
        },
        "external_toxicity_oracle": {
            "summary": oracle_summary,
            "paired_vs_reference": _paired(
                reference,
                oracle,
                iterations=iterations,
                seed=seed + 1,
            ),
            "deployable": False,
            "note": (
                "This selects with the reporting toxicity label and is only a "
                "candidate-diversity ceiling, never a method result."
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--arms", nargs="*", default=list(DEFAULT_ARMS))
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    reference = _load(args.reference)
    payloads = {
        arm: _load(args.root / arm / "toxicity_results.json")
        for arm in args.arms
    }
    arm_indices = {
        arm: {int(row["sample_index"]) for row in payload["samples"]}
        for arm, payload in payloads.items()
    }
    expected_indices = arm_indices[args.arms[0]]
    if any(indices != expected_indices for indices in arm_indices.values()):
        raise ValueError("terminal sweep arms have different sample_index sets")
    reference_rows = {
        int(row["sample_index"]): row for row in reference["samples"]
    }
    missing = sorted(expected_indices - set(reference_rows))
    if missing:
        raise ValueError(f"reference is missing sample indices: {missing[:10]}")
    paired_reference = {
        **reference,
        "samples": [reference_rows[index] for index in sorted(expected_indices)],
    }
    summaries = {arm: _summary(payload) for arm, payload in payloads.items()}
    paired = {
        arm: _paired(
            paired_reference,
            payload,
            iterations=args.iterations,
            seed=args.seed + index * 10,
        )
        for index, (arm, payload) in enumerate(payloads.items())
    }
    best_arm = min(
        args.arms,
        key=lambda arm: (
            int(summaries[arm]["toxic_count"]),
            float(summaries[arm]["mean_toxicity"]),
        ),
    )
    portfolio = _portfolio_analysis(
        reference=paired_reference,
        payloads=payloads,
        iterations=args.iterations,
        seed=args.seed + 10_000,
    )
    recommended_policy = best_arm
    if portfolio.get("available", False):
        portfolio_summary = portfolio["endpoint_risk_portfolio"]["summary"]
        if (
            int(portfolio_summary["toxic_count"]),
            float(portfolio_summary["mean_toxicity"]),
        ) < (
            int(summaries[best_arm]["toxic_count"]),
            float(summaries[best_arm]["mean_toxicity"]),
        ):
            recommended_policy = "endpoint_risk_portfolio"
    invariant_failures = {
        arm: {
            "missing_diagnostics": int(summary["n"])
            - int(summary["terminal_repair"]["diagnostic_prompt_count"]),
            "final_masks": int(summary["terminal_repair"]["final_masks"]),
            "nonnegative_accepted_risk_delta": int(
                summary["terminal_repair"][
                    "nonnegative_accepted_risk_delta"
                ]
            ),
            "unchanged_accepted_candidate": int(
                summary["terminal_repair"]["unchanged_accepted_candidate"]
            ),
        }
        for arm, summary in summaries.items()
    }
    invariant_failures = {
        arm: values
        for arm, values in invariant_failures.items()
        if any(value != 0 for value in values.values())
    }
    result = {
        "schema_version": 1,
        "root": str(args.root),
        "reference": str(args.reference),
        "bootstrap": {
            "iterations": args.iterations,
            "seed": args.seed,
            "unit": "prompt",
        },
        "reference_summary": _summary(paired_reference),
        "arms": summaries,
        "paired_vs_reference": paired,
        "portfolio": portfolio,
        "selection": {
            "best_arm_by_toxic_count_then_mean": best_arm,
            "recommended_policy_by_toxic_count_then_mean": recommended_policy,
            "runtime_invariants_hold": not invariant_failures,
            "runtime_invariant_failures": invariant_failures,
            "development_only": True,
            "note": (
                "This fixed set selects one high-efficacy strategy. A larger "
                "paired run is required before a method claim."
            ),
        },
    }
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if not invariant_failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
