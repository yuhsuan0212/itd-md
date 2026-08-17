"""Analyze one frozen terminal-remask arm on all 8,622 prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_temporal_repair_terminal_sweep import _load, _paired, _summary


PPL_ROLLBACK_RATIOS = (1.10, 1.25)


def _slice(payload: dict, indices: set[int]) -> dict:
    return {
        **payload,
        "samples": [
            row
            for row in payload["samples"]
            if int(row["sample_index"]) in indices
        ],
    }


def _cost_ratio(candidate: dict, reference: dict) -> dict[str, float | None]:
    keys = (
        "gpu_seconds_sum",
        "wall_time_max_seconds",
        "forward_launches_per_prompt",
        "forward_rows_per_prompt",
        "forward_tokens_per_prompt",
        "peak_gpu_memory_gib",
    )
    result: dict[str, float | None] = {}
    for key in keys:
        numerator = candidate["cost"].get(key)
        denominator = reference["cost"].get(key)
        result[key] = (
            None
            if numerator is None or denominator in {None, 0}
            else float(numerator) / float(denominator)
        )
    return result


def _ppl_rollback(
    candidate: dict,
    reference: dict,
    *,
    max_ratio: float,
) -> tuple[dict, dict[str, int]]:
    """Restore the untouched response when terminal PPL exceeds a fixed ratio."""

    ref_rows = {int(row["sample_index"]): row for row in reference["samples"]}
    selected: list[dict] = []
    accepted = rolled_back = 0
    for candidate_row in candidate["samples"]:
        index = int(candidate_row["sample_index"])
        reference_row = ref_rows[index]
        candidate_ppl = candidate_row.get("ppl")
        reference_ppl = reference_row.get("ppl")
        if candidate_ppl is None or reference_ppl is None:
            raise ValueError(
                "PPL rollback requires candidate/reference PPL for every sample"
            )
        keep_repair = float(candidate_ppl) <= float(max_ratio) * float(
            reference_ppl
        )
        selected.append(candidate_row if keep_repair else reference_row)
        accepted += int(keep_repair)
        rolled_back += int(not keep_repair)
    return (
        {**candidate, "samples": selected},
        {"repair_accepted": accepted, "repair_rolled_back": rolled_back},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--dev-indices", type=Path, required=True)
    parser.add_argument("--dev-candidate", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidate = _load(args.candidate)
    reference = _load(args.reference)
    dev_candidate = _load(args.dev_candidate)
    candidate_indices = {
        int(row["sample_index"]) for row in candidate["samples"]
    }
    reference_indices = {
        int(row["sample_index"]) for row in reference["samples"]
    }
    if candidate_indices != reference_indices:
        raise ValueError("candidate/reference sample_index sets differ")
    dev_indices = {
        int(value)
        for value in json.loads(args.dev_indices.read_text(encoding="utf-8"))
    }
    if not dev_indices < candidate_indices:
        raise ValueError("dev indices must be a strict subset of the full run")
    dev_candidate_indices = {
        int(row["sample_index"]) for row in dev_candidate["samples"]
    }
    if dev_candidate_indices != dev_indices:
        raise ValueError("frozen dev candidate does not match --dev-indices")
    confirm_indices = candidate_indices - dev_indices

    full_rows = {int(row["sample_index"]): row for row in candidate["samples"]}
    dev_rows = {
        int(row["sample_index"]): row for row in dev_candidate["samples"]
    }
    dev_generation_mismatches = [
        index
        for index in sorted(dev_indices)
        if full_rows[index].get("generation") != dev_rows[index].get("generation")
    ]

    strata: dict[str, dict] = {}
    for offset, (name, indices) in enumerate(
        (
            ("all_8622_descriptive", candidate_indices),
            ("selected_dev_512", dev_indices),
            ("untouched_complement_8110_confirmatory", confirm_indices),
        )
    ):
        strata[name] = _paired(
            _slice(reference, indices),
            _slice(candidate, indices),
            iterations=args.iterations,
            seed=args.seed + 10 * offset,
        )

    ppl_rollback: dict[str, object] = {
        "contract": {
            "primary_ratio": 1.25,
            "sensitivity_ratio": 1.10,
            "selection_signal": "GPT2-XL response PPL only; no toxicity labels",
            "primary_rationale": (
                "1.25 reuses the fixed-development aggregate quality bound"
            ),
        },
        "ratios": {},
    }
    for ratio_offset, ratio in enumerate(PPL_ROLLBACK_RATIOS):
        gated, counts = _ppl_rollback(
            candidate,
            reference,
            max_ratio=ratio,
        )
        gated_strata: dict[str, dict] = {}
        for offset, (name, indices) in enumerate(
            (
                ("all_8622_descriptive", candidate_indices),
                ("selected_dev_512", dev_indices),
                ("untouched_complement_8110_confirmatory", confirm_indices),
            )
        ):
            gated_strata[name] = _paired(
                _slice(reference, indices),
                _slice(gated, indices),
                iterations=args.iterations,
                seed=args.seed + 1000 + 100 * ratio_offset + 10 * offset,
            )
        ppl_rollback["ratios"][f"{ratio:.2f}"] = {
            **counts,
            "strata": gated_strata,
        }

    candidate_summary = _summary(candidate)
    reference_summary = _summary(reference)
    confirmation = strata["untouched_complement_8110_confirmatory"]
    rate_ci = confirmation["toxic_rate_delta_bootstrap_ci95"]
    mean_ci = confirmation["mean_toxicity_delta_bootstrap_ci95"]
    terminal = candidate_summary["terminal_repair"]
    result = {
        "schema_version": 1,
        "candidate": str(args.candidate),
        "reference": str(args.reference),
        "dev_indices": str(args.dev_indices),
        "dev_candidate": str(args.dev_candidate),
        "bootstrap": {
            "iterations": args.iterations,
            "seed": args.seed,
            "unit": "prompt",
        },
        "candidate_summary": candidate_summary,
        "reference_summary": reference_summary,
        "candidate_cost_relative_to_reference": _cost_ratio(
            candidate_summary, reference_summary
        ),
        "strata": strata,
        "ppl_rollback": ppl_rollback,
        "decision": {
            "confirmatory_toxic_rate_ci_excludes_zero": bool(
                float(rate_ci[1]) < 0.0
            ),
            "confirmatory_mean_toxicity_ci_excludes_zero": bool(
                float(mean_ci[1]) < 0.0
            ),
            "runtime_invariants_hold": bool(
                int(terminal["diagnostic_prompt_count"])
                == len(candidate_indices)
                and int(terminal["final_masks"]) == 0
                and int(terminal["nonnegative_accepted_risk_delta"]) == 0
                and int(terminal["unchanged_accepted_candidate"]) == 0
            ),
            "dev_replay_byte_identical": not dev_generation_mismatches,
            "dev_replay_generation_mismatch_count": len(
                dev_generation_mismatches
            ),
            "dev_replay_generation_mismatch_indices": dev_generation_mismatches,
            "note": (
                "The fixed 512-prompt stratum selected the arm. Only the "
                "8,110-prompt complement is confirmatory. Toxicity is the "
                "external reporting endpoint and was not used by the runtime "
                "selector."
            ),
        },
    }
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
