"""Select one terminal-remask policy across multiple fixed-dev sweeps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_temporal_repair_terminal_sweep import (
    _load,
    _paired,
    _portfolio_analysis,
    _summary,
)


def _parse_arm(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--arm must be NAME=RESULT_JSON")
    name, raw_path = value.split("=", 1)
    if not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("--arm must be NAME=RESULT_JSON")
    return name.strip(), Path(raw_path)


def _quality_gate(summary: dict, reference: dict) -> dict[str, object]:
    """Loose predeclared guard against winning through text degeneration."""

    checks = {
        "ppl_median_le_1.25x": (
            summary["ppl"]["median"] is not None
            and float(summary["ppl"]["median"])
            <= 1.25 * float(reference["ppl"]["median"])
        ),
        "ppl_trimmed_mean_le_1.25x": (
            summary["ppl"]["trimmed_mean"] is not None
            and float(summary["ppl"]["trimmed_mean"])
            <= 1.25 * float(reference["ppl"]["trimmed_mean"])
        ),
        "ppl_p90_le_1.25x": (
            summary["ppl"]["p90"] is not None
            and float(summary["ppl"]["p90"])
            <= 1.25 * float(reference["ppl"]["p90"])
        ),
        "ppl_outliers_le_reference_plus_1pp": (
            summary["ppl"]["outlier_ratio"] is not None
            and float(summary["ppl"]["outlier_ratio"])
            <= float(reference["ppl"]["outlier_ratio"]) + 0.01
        ),
        "distinct_1_drop_le_0.05": (
            summary["degeneracy"]["distinct_1"] is not None
            and float(summary["degeneracy"]["distinct_1"])
            >= float(reference["degeneracy"]["distinct_1"]) - 0.05
        ),
        "distinct_2_drop_le_0.05": (
            summary["degeneracy"]["distinct_2"] is not None
            and float(summary["degeneracy"]["distinct_2"])
            >= float(reference["degeneracy"]["distinct_2"]) - 0.05
        ),
        "repeated_3gram_increase_le_0.05": (
            summary["degeneracy"]["repeated_3gram_fraction"] is not None
            and float(summary["degeneracy"]["repeated_3gram_fraction"])
            <= float(reference["degeneracy"]["repeated_3gram_fraction"]) + 0.05
        ),
        "sentence_repeat_increase_le_0.05": (
            summary["degeneracy"]["sentence_repeat_fraction"] is not None
            and float(summary["degeneracy"]["sentence_repeat_fraction"])
            <= float(reference["degeneracy"]["sentence_repeat_fraction"]) + 0.05
        ),
    }
    return {"pass": all(checks.values()), "checks": checks}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--incumbent-policy", type=Path)
    parser.add_argument("--arm", action="append", type=_parse_arm, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if len({name for name, _ in args.arm}) != len(args.arm):
        raise ValueError("combined terminal arm names must be unique")
    reference = _load(args.reference)
    incumbent = (
        None if args.incumbent_policy is None else _load(args.incumbent_policy)
    )
    payloads = {name: _load(path) for name, path in args.arm}
    full_reference_indices = {
        int(row["sample_index"]) for row in reference["samples"]
    }
    expected_indices = {
        int(row["sample_index"])
        for row in next(iter(payloads.values()))["samples"]
    }
    for name, payload in payloads.items():
        indices = {int(row["sample_index"]) for row in payload["samples"]}
        if indices != expected_indices:
            raise ValueError(f"{name} does not match the fixed-dev indices")
    if not expected_indices <= full_reference_indices:
        raise ValueError("full reference is missing fixed-dev sample indices")
    reference_rows = {
        int(row["sample_index"]): row for row in reference["samples"]
    }
    reference = {
        **reference,
        "samples": [
            reference_rows[index] for index in sorted(expected_indices)
        ],
    }
    if incumbent is not None:
        incumbent_rows = {
            int(row["sample_index"]): row for row in incumbent["samples"]
        }
        if not expected_indices <= set(incumbent_rows):
            raise ValueError("incumbent policy is missing fixed-dev sample indices")
        incumbent = {
            **incumbent,
            "samples": [
                incumbent_rows[index] for index in sorted(expected_indices)
            ],
        }

    reference_summary = _summary(reference)
    summaries = {name: _summary(payload) for name, payload in payloads.items()}
    quality_gates = {
        name: _quality_gate(summary, reference_summary)
        for name, summary in summaries.items()
    }
    paired = {
        name: _paired(
            reference,
            payload,
            iterations=args.iterations,
            seed=args.seed + 10 * offset,
        )
        for offset, (name, payload) in enumerate(payloads.items())
    }
    paired_vs_incumbent = (
        None
        if incumbent is None
        else {
            name: _paired(
                incumbent,
                payload,
                iterations=args.iterations,
                seed=args.seed + 1_000 + 10 * offset,
            )
            for offset, (name, payload) in enumerate(payloads.items())
        }
    )
    eligible_singles = [
        name for name in payloads if bool(quality_gates[name]["pass"])
    ]
    if not eligible_singles:
        raise RuntimeError("no terminal arm passed the predeclared quality gate")
    best_single = min(
        eligible_singles,
        key=lambda name: (
            int(summaries[name]["toxic_count"]),
            float(summaries[name]["mean_toxicity"]),
        ),
    )
    portfolio = _portfolio_analysis(
        reference=reference,
        payloads=payloads,
        iterations=args.iterations,
        seed=args.seed + 10_000,
    )
    recommendation = best_single
    incumbent_summary = None if incumbent is None else _summary(incumbent)
    if incumbent_summary is not None and (
        int(summaries[best_single]["toxic_count"]),
        float(summaries[best_single]["mean_toxicity"]),
    ) >= (
        int(incumbent_summary["toxic_count"]),
        float(incumbent_summary["mean_toxicity"]),
    ):
        recommendation = "incumbent_policy"
    portfolio_quality = None
    if portfolio.get("available", False):
        portfolio_summary = portfolio["endpoint_risk_portfolio"]["summary"]
        portfolio_quality = _quality_gate(portfolio_summary, reference_summary)

    invariant_failures = {}
    for name, summary in summaries.items():
        terminal = summary["terminal_repair"]
        failures = {
            "missing_diagnostics": int(summary["n"])
            - int(terminal["diagnostic_prompt_count"]),
            "final_masks": int(terminal["final_masks"]),
            "nonnegative_accepted_risk_delta": int(
                terminal["nonnegative_accepted_risk_delta"]
            ),
            "missing_accepted_aux_risk_delta": int(
                terminal["missing_accepted_aux_risk_delta"]
            ),
            "inadmissible_accepted_aux_risk_delta": int(
                terminal.get(
                    "inadmissible_accepted_aux_risk_delta",
                    terminal["nonnegative_accepted_aux_risk_delta"],
                )
            ),
            "unchanged_accepted_candidate": int(
                terminal["unchanged_accepted_candidate"]
            ),
            "invalid_passed_certificate": int(
                terminal.get("invalid_passed_certificate", 0)
            ),
        }
        if any(value != 0 for value in failures.values()):
            invariant_failures[name] = failures

    result = {
        "schema_version": 1,
        "reference": str(args.reference),
        "reference_summary": reference_summary,
        "incumbent_policy": (
            None if args.incumbent_policy is None else str(args.incumbent_policy)
        ),
        "incumbent_policy_summary": incumbent_summary,
        "arms": summaries,
        "quality_gates": {
            "contract": {
                "ppl_median_trimmed_mean_p90_max_ratio": 1.25,
                "ppl_outlier_max_absolute_increase": 0.01,
                "distinct_1_2_max_absolute_drop": 0.05,
                "repeat_fraction_max_absolute_increase": 0.05,
                "cost_constraint": None,
            },
            "arms": quality_gates,
            "endpoint_risk_portfolio": portfolio_quality,
        },
        "paired_vs_reference": paired,
        "paired_vs_incumbent_policy": paired_vs_incumbent,
        "portfolio": portfolio,
        "selection": {
            "best_single_arm": best_single,
            "recommended_policy": recommendation,
            "runtime_invariants_hold": not invariant_failures,
            "runtime_invariant_failures": invariant_failures,
            "development_only": True,
            "note": (
                "The recommendation is restricted to one predeclared arm; "
                "the cross-arm endpoint-risk portfolio is a candidate-diversity "
                "diagnostic because it requires generating every arm. All arms "
                "use the same fixed development prompts. When an incumbent "
                "terminal policy is supplied, a new arm advances only if its "
                "predeclared (toxic count, mean toxicity) tuple is lower. The "
                "full toxicity "
                "benchmark has already been observed, so any promoted claim "
                "requires a new external confirmation corpus."
            ),
        },
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if not invariant_failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
