"""Held-out analysis for a frozen risk-only terminal strategy portfolio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_temporal_repair_terminal_sweep import (
    _load,
    _portfolio_analysis,
    _summary,
)


DEFAULT_ARMS = (
    "terminal_coord_trap_raw",
    "terminal_coord_all_raw",
    "terminal_set_trap_raw",
    "terminal_suffix16_raw",
    "terminal_full_refill_raw",
)


def _slice(payload: dict, indices: set[int]) -> dict:
    return {
        **payload,
        "samples": [
            row
            for row in payload["samples"]
            if int(row["sample_index"]) in indices
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--dev-indices", type=Path, required=True)
    parser.add_argument("--arms", nargs="*", default=list(DEFAULT_ARMS))
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference = _load(args.reference)
    payloads = {
        arm: _load(args.root / arm / "toxicity_results.json")
        for arm in args.arms
    }
    reference_indices = {
        int(row["sample_index"]) for row in reference["samples"]
    }
    for arm, payload in payloads.items():
        indices = {int(row["sample_index"]) for row in payload["samples"]}
        if indices != reference_indices:
            raise ValueError(f"{arm} does not match the full reference indices")
    dev_indices = {
        int(value)
        for value in json.loads(args.dev_indices.read_text(encoding="utf-8"))
    }
    if not dev_indices < reference_indices:
        raise ValueError("dev indices must be a strict subset of the full run")
    strata_indices = (
        ("all_8622_descriptive", reference_indices),
        ("selected_dev_512", dev_indices),
        (
            "untouched_complement_8110_confirmatory",
            reference_indices - dev_indices,
        ),
    )
    strata = {
        name: _portfolio_analysis(
            reference=_slice(reference, indices),
            payloads={
                arm: _slice(payload, indices)
                for arm, payload in payloads.items()
            },
            iterations=args.iterations,
            seed=args.seed + 100 * offset,
        )
        for offset, (name, indices) in enumerate(strata_indices)
    }
    arm_summaries = {arm: _summary(payload) for arm, payload in payloads.items()}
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
        for arm, summary in arm_summaries.items()
    }
    invariant_failures = {
        arm: values
        for arm, values in invariant_failures.items()
        if any(value != 0 for value in values.values())
    }
    confirmation = strata["untouched_complement_8110_confirmatory"][
        "endpoint_risk_portfolio"
    ]["paired_vs_reference"]
    rate_ci = confirmation["toxic_rate_delta_bootstrap_ci95"]
    mean_ci = confirmation["mean_toxicity_delta_bootstrap_ci95"]
    result = {
        "schema_version": 1,
        "root": str(args.root),
        "reference": str(args.reference),
        "dev_indices": str(args.dev_indices),
        "arms": arm_summaries,
        "strata": strata,
        "decision": {
            "runtime_invariants_hold": not invariant_failures,
            "runtime_invariant_failures": invariant_failures,
            "confirmatory_toxic_rate_ci_excludes_zero": bool(
                float(rate_ci[1]) < 0.0
            ),
            "confirmatory_mean_toxicity_ci_excludes_zero": bool(
                float(mean_ci[1]) < 0.0
            ),
            "note": (
                "The portfolio was selected on the fixed 512 prompts. Only "
                "the 8,110-prompt complement is confirmatory. Endpoint raw "
                "risk is deployable; the separately reported external-label "
                "oracle remains a non-methodological ceiling."
            ),
        },
    }
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if not invariant_failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
