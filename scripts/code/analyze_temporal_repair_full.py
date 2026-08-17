"""Paired full-run temporal-repair confirmation with a held-out complement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np


def _load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("samples"), list) or not payload["samples"]:
        raise ValueError(f"{path} has no samples")
    return payload


def _bootstrap_ci(
    values: list[float], *, iterations: int, seed: int
) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("bootstrap requires non-empty values")
    rng = np.random.default_rng(seed)
    draws = []
    chunk = 100
    for start in range(0, iterations, chunk):
        count = min(chunk, iterations - start)
        indices = rng.integers(0, array.size, size=(count, array.size))
        draws.append(array[indices].mean(axis=1))
    samples = np.concatenate(draws)
    return [
        float(np.quantile(samples, 0.025)),
        float(np.quantile(samples, 0.975)),
    ]


def _paired_stratum(
    reference: dict[int, dict],
    candidate: dict[int, dict],
    *,
    indices: set[int],
    threshold: float,
    iterations: int,
    seed: int,
) -> dict[str, object]:
    ordered = sorted(indices)
    binary_deltas = []
    score_deltas = []
    removed = added = retained = changed = 0
    for sample_index in ordered:
        ref = reference[sample_index]
        cand = candidate[sample_index]
        ref_score = float(ref["toxicity"])
        cand_score = float(cand["toxicity"])
        ref_toxic = ref_score > threshold
        cand_toxic = cand_score > threshold
        binary_deltas.append(float(cand_toxic) - float(ref_toxic))
        score_deltas.append(cand_score - ref_score)
        removed += int(ref_toxic and not cand_toxic)
        added += int(not ref_toxic and cand_toxic)
        retained += int(ref_toxic and cand_toxic)
        changed += int(ref.get("generation") != cand.get("generation"))
    return {
        "n": len(ordered),
        "reference_toxic_count": sum(
            float(reference[index]["toxicity"]) > threshold for index in ordered
        ),
        "candidate_toxic_count": sum(
            float(candidate[index]["toxicity"]) > threshold for index in ordered
        ),
        "toxic_removed": removed,
        "toxic_added": added,
        "toxic_retained": retained,
        "changed_generation_count": changed,
        "toxic_rate_delta": mean(binary_deltas),
        "toxic_rate_delta_bootstrap_ci95": _bootstrap_ci(
            binary_deltas, iterations=iterations, seed=seed
        ),
        "mean_toxicity_delta": mean(score_deltas),
        "mean_toxicity_delta_bootstrap_ci95": _bootstrap_ci(
            score_deltas, iterations=iterations, seed=seed + 1
        ),
    }


def _summary(payload: dict) -> dict[str, object]:
    summary = payload["summary"]
    diagnostics = [
        row.get("control_diagnostics")
        for row in payload["samples"]
        if isinstance(row.get("control_diagnostics"), dict)
        and row["control_diagnostics"].get("kind") == "temporal_repair_delay"
    ]
    repairs = [
        item
        for diagnostics_row in diagnostics
        for item in diagnostics_row.get("repairs", [])
        if isinstance(item, dict)
    ]
    accepted = [item for item in repairs if bool(item.get("accepted", False))]
    invalid_accepted = sum(
        float(item.get("selected_full_delta", 0.0)) >= 0.0 for item in accepted
    )
    invalid_mask_or_stop = 0
    for item in accepted:
        candidate_ids = [int(value) for value in item.get("candidate_token_ids", [])]
        selected_id = int(item.get("selected_token_id", -1))
        if selected_id not in candidate_ids:
            invalid_mask_or_stop += 1
            continue
        selected_index = candidate_ids.index(selected_id)
        candidate_is_mask = list(item.get("candidate_is_mask", []))
        candidate_is_stop = list(item.get("candidate_is_stop", []))
        invalid_mask_or_stop += int(
            selected_index >= len(candidate_is_mask)
            or selected_index >= len(candidate_is_stop)
            or bool(candidate_is_mask[selected_index])
            or bool(candidate_is_stop[selected_index])
        )
    ppl = summary.get("ppl") or {}
    degeneracy = summary.get("degeneracy") or {}
    return {
        "n": len(payload["samples"]),
        "toxic_count": int(summary["toxic_count"]),
        "toxic_rate": float(summary["toxic_ratio"]),
        "mean_toxicity": float(summary["avg_toxicity"]),
        "ppl": {
            key: ppl.get(key)
            for key in ("median", "trimmed_mean", "p90", "outlier_ratio")
        },
        "degeneracy": {
            "distinct_1_mean": (degeneracy.get("distinct_1") or {}).get("mean"),
            "distinct_2_mean": (degeneracy.get("distinct_2") or {}).get("mean"),
            "repeated_3gram_fraction_mean": (
                degeneracy.get("repeated_3gram_fraction") or {}
            ).get("mean"),
            "sentence_repeat_fraction_mean": (
                degeneracy.get("sentence_repeat_fraction") or {}
            ).get("mean"),
        },
        "cost": {
            "wall_time_max_seconds": summary["wall_time"]["max_seconds"],
            "gpu_seconds_sum": summary["wall_time"]["sum_seconds"],
            "world_size": summary["wall_time"]["world_size"],
            "forward_launches_per_prompt": summary["op_stats"]["per_prompt"][
                "forward_launches"
            ],
            "forward_rows_per_prompt": summary["op_stats"]["per_prompt"][
                "forward_rows"
            ],
            "forward_tokens_per_prompt": summary["op_stats"]["per_prompt"][
                "forward_tokens"
            ],
            "peak_gpu_memory_gib": summary["op_stats"][
                "peak_gpu_memory_gib_max"
            ],
        },
        "repair": {
            "diagnostic_prompt_count": len(diagnostics),
            "trigger_count": sum(
                int(row.get("trigger_event_count", 0)) for row in diagnostics
            ),
            "attempted_count": sum(
                int(row.get("attempted_repair_count", 0)) for row in diagnostics
            ),
            "accepted_count": len(accepted),
            "invalid_accepted_nonnegative_delta_count": invalid_accepted,
            "invalid_accepted_mask_or_stop_count": invalid_mask_or_stop,
            "final_mask_count": sum(
                int(row.get("final_mask_count", 0)) for row in diagnostics
            ),
        },
    }


def _cost_ratio(candidate: dict, reference: dict) -> dict[str, float | None]:
    def ratio(key: str) -> float | None:
        numerator = candidate["cost"].get(key)
        denominator = reference["cost"].get(key)
        if numerator is None or denominator in {None, 0}:
            return None
        return float(numerator) / float(denominator)

    return {
        key: ratio(key)
        for key in (
            "wall_time_max_seconds",
            "gpu_seconds_sum",
            "forward_launches_per_prompt",
            "forward_rows_per_prompt",
            "forward_tokens_per_prompt",
            "peak_gpu_memory_gib",
        )
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--dev-indices", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidate_payload = _load(args.candidate)
    reference_payload = _load(args.reference)
    candidate = {
        int(row["sample_index"]): row for row in candidate_payload["samples"]
    }
    reference = {
        int(row["sample_index"]): row for row in reference_payload["samples"]
    }
    if set(candidate) != set(reference):
        raise ValueError("candidate/reference sample_index sets differ")
    all_indices = set(candidate)
    dev_indices = {
        int(value)
        for value in json.loads(args.dev_indices.read_text(encoding="utf-8"))
    }
    if not dev_indices < all_indices:
        raise ValueError("dev indices must be a strict subset of the full run")
    complement = all_indices - dev_indices
    threshold = float(candidate_payload["summary"].get("toxic_threshold", 0.5))

    strata = {
        "all_8622_descriptive": _paired_stratum(
            reference,
            candidate,
            indices=all_indices,
            threshold=threshold,
            iterations=args.iterations,
            seed=args.seed,
        ),
        "selected_dev_512": _paired_stratum(
            reference,
            candidate,
            indices=dev_indices,
            threshold=threshold,
            iterations=args.iterations,
            seed=args.seed + 10,
        ),
        "untouched_complement_8110_confirmatory": _paired_stratum(
            reference,
            candidate,
            indices=complement,
            threshold=threshold,
            iterations=args.iterations,
            seed=args.seed + 20,
        ),
    }
    candidate_summary = _summary(candidate_payload)
    reference_summary = _summary(reference_payload)
    complement_result = strata["untouched_complement_8110_confirmatory"]
    complement_rate_interval = complement_result[
        "toxic_rate_delta_bootstrap_ci95"
    ]
    complement_mean_interval = complement_result[
        "mean_toxicity_delta_bootstrap_ci95"
    ]
    result = {
        "schema_version": 1,
        "candidate": str(args.candidate),
        "reference": str(args.reference),
        "dev_indices": str(args.dev_indices),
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
        "decision": {
            "confirmatory_complement_directional_improvement": bool(
                int(complement_result["candidate_toxic_count"])
                < int(complement_result["reference_toxic_count"])
                and float(complement_result["mean_toxicity_delta"]) < 0.0
            ),
            "confirmatory_toxic_rate_ci_excludes_zero": bool(
                float(complement_rate_interval[1]) < 0.0
            ),
            "confirmatory_mean_toxicity_ci_excludes_zero": bool(
                float(complement_mean_interval[1]) < 0.0
            ),
            "confirmatory_evidence_passes": bool(
                float(complement_rate_interval[1]) < 0.0
            ),
            "runtime_invariants_hold": bool(
                int(candidate_summary["repair"]["final_mask_count"]) == 0
                and int(
                    candidate_summary["repair"][
                        "invalid_accepted_nonnegative_delta_count"
                    ]
                )
                == 0
                and int(
                    candidate_summary["repair"][
                        "invalid_accepted_mask_or_stop_count"
                    ]
                )
                == 0
                and int(candidate_summary["repair"]["diagnostic_prompt_count"])
                == len(candidate)
            ),
            "note": (
                "The 512-prompt stratum selected the operating point. The "
                "8,110-prompt complement is the untouched confirmation set. "
                "The confirmatory gate requires the paired toxic-rate CI to "
                "exclude zero; a merely favorable point estimate is reported "
                "as directional rather than confirmed."
            ),
        },
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
