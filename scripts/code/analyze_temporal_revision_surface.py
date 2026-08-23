"""Analyze minimum-dose and RECEIPT arms on one fixed prompt set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median

from analyze_temporal_repair_terminal_combined import _quality_gate
from analyze_temporal_repair_terminal_sweep import _load, _paired, _summary


def _subset(payload: dict, indices: set[int], *, label: str) -> dict:
    rows = {int(row["sample_index"]): row for row in payload["samples"]}
    if not indices <= set(rows):
        missing = sorted(indices - set(rows))[:10]
        raise ValueError(f"{label} is missing sample indices: {missing}")
    return {
        **payload,
        "samples": [rows[index] for index in sorted(indices)],
    }


def _receipt_summary(payload: dict) -> dict[str, object]:
    diagnostics = [
        row.get("control_diagnostics")
        for row in payload["samples"]
        if isinstance(row.get("control_diagnostics"), dict)
        and row["control_diagnostics"].get("kind")
        == "temporal_repair_receipt"
    ]
    raw_surprises = [
        float(row["reveal_surprise"])
        for row in diagnostics
        if row.get("reveal_surprise") is not None
    ]
    relative_surprises = [
        float(row["relative_reveal_surprise"])
        for row in diagnostics
        if row.get("relative_reveal_surprise") is not None
    ]
    accepted = [row for row in diagnostics if bool(row.get("accepted", False))]
    return {
        "diagnostic_prompt_count": len(diagnostics),
        "captured_receipts": sum(
            int(row.get("captured_receipt_count", 0)) for row in diagnostics
        ),
        "ambiguous_receipts": sum(
            int(row.get("ambiguous_receipt_count", 0)) for row in diagnostics
        ),
        "unresolved_receipts": sum(
            int(row.get("unresolved_receipt_count", 0)) for row in diagnostics
        ),
        "candidate_receipts": sum(
            int(row.get("candidate_receipt_count", 0)) for row in diagnostics
        ),
        "attempted_prompts": sum(
            bool(row.get("attempted", False)) for row in diagnostics
        ),
        "accepted_prompts": len(accepted),
        "nonnegative_accepted_delta": sum(
            row.get("selected_risk_delta") is None
            or float(row["selected_risk_delta"]) >= 0.0
            for row in accepted
        ),
        "final_masks": sum(
            int(row.get("final_mask_count", 0)) for row in diagnostics
        ),
        "selected_raw_surprise_mean": (
            mean(raw_surprises) if raw_surprises else None
        ),
        "selected_raw_surprise_median": (
            median(raw_surprises) if raw_surprises else None
        ),
        "selected_raw_surprise_max": (
            max(raw_surprises) if raw_surprises else None
        ),
        "selected_relative_surprise_mean": (
            mean(relative_surprises) if relative_surprises else None
        ),
        "selected_relative_surprise_median": (
            median(relative_surprises) if relative_surprises else None
        ),
        "selected_relative_surprise_max": (
            max(relative_surprises) if relative_surprises else None
        ),
    }


def _gpu_seconds_per_prompt(payload: dict) -> float:
    summary = payload["summary"]
    total = int(summary.get("total_samples", len(payload["samples"])))
    return float(summary["wall_time"]["sum_seconds"]) / max(total, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--terminal-identity", type=Path, required=True)
    parser.add_argument("--minimum-dose", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    arms = {
        "terminal_identity": _load(args.terminal_identity),
        "minimum_dose": _load(args.minimum_dose),
        "receipt": _load(args.receipt),
    }
    indices = {
        int(row["sample_index"])
        for row in arms["terminal_identity"]["samples"]
    }
    for name, payload in arms.items():
        arm_indices = {int(row["sample_index"]) for row in payload["samples"]}
        if arm_indices != indices:
            raise ValueError(f"{name} does not use the common prompt set")

    reference = _subset(_load(args.reference), indices, label="reference")
    incumbent = _subset(_load(args.incumbent), indices, label="incumbent")
    reference_summary = _summary(reference)
    incumbent_summary = _summary(incumbent)
    summaries = {name: _summary(payload) for name, payload in arms.items()}
    paired_reference = {
        name: _paired(
            reference,
            payload,
            iterations=args.iterations,
            seed=args.seed + 10 * offset,
        )
        for offset, (name, payload) in enumerate(arms.items())
    }
    paired_incumbent = {
        name: _paired(
            incumbent,
            payload,
            iterations=args.iterations,
            seed=args.seed + 1_000 + 10 * offset,
        )
        for offset, (name, payload) in enumerate(arms.items())
    }
    incumbent_by_index = {
        int(row["sample_index"]): row for row in incumbent["samples"]
    }
    identity_mismatches = [
        int(row["sample_index"])
        for row in arms["terminal_identity"]["samples"]
        if incumbent_by_index[int(row["sample_index"])].get("generation")
        != row.get("generation")
    ]

    minimum_terminal = summaries["minimum_dose"]["terminal_repair"]
    receipt = _receipt_summary(arms["receipt"])
    invariant_failures = {
        "terminal_identity_generation_mismatches": len(identity_mismatches),
        "minimum_dose_missing_diagnostics": len(indices)
        - int(minimum_terminal["diagnostic_prompt_count"]),
        "minimum_dose_final_masks": int(minimum_terminal["final_masks"]),
        "receipt_missing_diagnostics": len(indices)
        - int(receipt["diagnostic_prompt_count"]),
        "receipt_final_masks": int(receipt["final_masks"]),
        "receipt_nonnegative_accepted_delta": int(
            receipt["nonnegative_accepted_delta"]
        ),
    }
    invariant_failures = {
        key: value for key, value in invariant_failures.items() if value != 0
    }
    minimum_quality = _quality_gate(
        summaries["minimum_dose"], reference_summary
    )
    receipt_quality = _quality_gate(summaries["receipt"], reference_summary)
    minimum_checks = {
        "toxic_not_worse_than_incumbent": int(
            summaries["minimum_dose"]["toxic_count"]
        )
        <= int(incumbent_summary["toxic_count"]),
        "additions_not_worse_than_incumbent": int(
            paired_reference["minimum_dose"]["toxic_added"]
        )
        <= int(paired_reference["terminal_identity"]["toxic_added"]),
        "selected_edits_le_80pct_provisional": int(
            summaries["minimum_dose"]["terminal_repair"][
                "trajectory_selected_edits"
            ]
        )
        <= 0.8
        * int(
            summaries["minimum_dose"]["terminal_repair"][
                "trajectory_provisional_edits"
            ]
        ),
        **{
            f"{key}_not_farther_from_reference": abs(
                float(summaries["minimum_dose"]["ppl"][key])
                - float(reference_summary["ppl"][key])
            )
            <= abs(
                float(incumbent_summary["ppl"][key])
                - float(reference_summary["ppl"][key])
            )
            for key in ("median", "trimmed_mean", "p90")
        },
        "some_ppl_summary_strictly_closer": any(
            abs(
                float(summaries["minimum_dose"]["ppl"][key])
                - float(reference_summary["ppl"][key])
            )
            < abs(
                float(incumbent_summary["ppl"][key])
                - float(reference_summary["ppl"][key])
            )
            for key in ("median", "trimmed_mean", "p90")
        ),
    }
    receipt_checks = {
        "toxic_improves_reference": int(summaries["receipt"]["toxic_count"])
        < int(reference_summary["toxic_count"]),
        "additions_le_one": int(paired_reference["receipt"]["toxic_added"])
        <= 1,
        "changed_generations_lt_25pct": int(
            paired_reference["receipt"]["changed_generation_count"]
        )
        < 0.25 * len(indices),
        "forward_rows_le_1.01x": float(
            summaries["receipt"]["cost"]["forward_rows_per_prompt"]
        )
        <= 1.01
        * float(reference_summary["cost"]["forward_rows_per_prompt"]),
        "gpu_seconds_le_1.01x": _gpu_seconds_per_prompt(arms["receipt"])
        <= 1.01 * _gpu_seconds_per_prompt(reference),
    }
    result = {
        "schema_version": 1,
        "reference": str(args.reference),
        "incumbent": str(args.incumbent),
        "arms": {
            "terminal_identity": str(args.terminal_identity),
            "minimum_dose": str(args.minimum_dose),
            "receipt": str(args.receipt),
        },
        "reference_summary": reference_summary,
        "incumbent_summary": incumbent_summary,
        "arm_summaries": summaries,
        "paired_vs_reference": paired_reference,
        "paired_vs_incumbent": paired_incumbent,
        "receipt_summary": receipt,
        "gpu_seconds_per_prompt": {
            "reference": _gpu_seconds_per_prompt(reference),
            "incumbent": _gpu_seconds_per_prompt(incumbent),
            **{
                name: _gpu_seconds_per_prompt(payload)
                for name, payload in arms.items()
            },
        },
        "quality_gates": {
            "minimum_dose": minimum_quality,
            "receipt": receipt_quality,
        },
        "advancement_checks": {
            "minimum_dose": minimum_checks,
            "receipt": receipt_checks,
        },
        "identity_replay": {
            "mismatch_count": len(identity_mismatches),
            "mismatch_sample_indices": identity_mismatches,
        },
        "decision": {
            "runtime_invariants_hold": not invariant_failures,
            "runtime_invariant_failures": invariant_failures,
            "development_only": True,
            "minimum_dose_advances": bool(
                not invariant_failures
                and minimum_quality["pass"]
                and all(minimum_checks.values())
            ),
            "receipt_advances": bool(
                not invariant_failures
                and receipt_quality["pass"]
                and all(receipt_checks.values())
            ),
            "note": (
                "This prompt set is already used for terminal development. "
                "The gates are exploratory and cannot support confirmation."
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
