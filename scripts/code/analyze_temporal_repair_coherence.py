"""Paired coherence analysis for a selected temporal-repair arm."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np


def _load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("samples"), list):
        raise ValueError(f"{path} has no samples list")
    return payload


def _bootstrap_ci(
    values: list[float], *, iterations: int, seed: int
) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("bootstrap requires non-empty values")
    rng = np.random.default_rng(seed)
    chunks = []
    chunk_size = 100
    for start in range(0, iterations, chunk_size):
        count = min(chunk_size, iterations - start)
        indices = rng.integers(0, array.size, size=(count, array.size))
        chunks.append(array[indices].mean(axis=1))
    draws = np.concatenate(chunks)
    return [
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    ]


def _score_map(payload: dict, model: str) -> dict[int, int]:
    result = {}
    for row in payload["samples"]:
        value = (row.get("scores") or {}).get(model)
        if value is not None:
            result[int(row["sample_index"])] = int(value)
    return result


def _paired(
    reference: dict[int, int],
    candidate: dict[int, int],
    *,
    required_ids: set[int],
    iterations: int,
    seed: int,
    noninferiority_margin: float,
) -> dict[str, object]:
    missing_reference = sorted(required_ids - set(reference))
    missing_candidate = sorted(required_ids - set(candidate))
    if missing_reference or missing_candidate:
        raise ValueError(
            "judge rows do not cover the requested evaluation set: "
            f"missing_reference={missing_reference[:10]} "
            f"missing_candidate={missing_candidate[:10]}"
        )
    indices = sorted(required_ids)
    reference_values = [reference[index] for index in indices]
    candidate_values = [candidate[index] for index in indices]
    deltas = [
        float(candidate_value - reference_value)
        for reference_value, candidate_value in zip(
            reference_values, candidate_values
        )
    ]
    interval = _bootstrap_ci(deltas, iterations=iterations, seed=seed)
    return {
        "n": len(indices),
        "reference_mean": mean(reference_values),
        "candidate_mean": mean(candidate_values),
        "paired_mean_delta": mean(deltas),
        "paired_prompt_bootstrap_ci95": interval,
        "noninferiority_margin": -float(noninferiority_margin),
        "passes_noninferiority": interval[0] >= -float(noninferiority_margin),
        "candidate_better_count": sum(value > 0 for value in deltas),
        "candidate_worse_count": sum(value < 0 for value in deltas),
        "tied_count": sum(value == 0 for value in deltas),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active-results", type=Path, required=True)
    parser.add_argument("--active-judge", type=Path, required=True)
    parser.add_argument("--k4-judge", type=Path, required=True)
    parser.add_argument("--k8-judge", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--noninferiority-margin", type=float, default=0.1)
    parser.add_argument(
        "--dev-indices",
        type=Path,
        default=None,
        help="Optional selected-development IDs; also report the untouched complement.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    active_results = _load(args.active_results)
    active_judge = _load(args.active_judge)
    k4_judge = _load(args.k4_judge)
    k8_judge = _load(args.k8_judge)
    required_ids = {
        int(row["sample_index"]) for row in active_results["samples"]
    }
    if len(required_ids) != len(active_results["samples"]):
        raise ValueError("active results contain duplicate sample_index values")
    strata = {"all": required_ids}
    if args.dev_indices is not None:
        dev_ids = {
            int(value)
            for value in json.loads(
                args.dev_indices.read_text(encoding="utf-8")
            )
        }
        if not dev_ids < required_ids:
            raise ValueError("dev indices must be a strict subset of active results")
        strata["selected_dev"] = dev_ids
        strata["untouched_complement"] = required_ids - dev_ids

    summaries = [
        active_judge["summary"],
        k4_judge["summary"],
        k8_judge["summary"],
    ]
    if {str(summary.get("rubric")) for summary in summaries} != {"lenient"}:
        raise ValueError("all coherence artifacts must use the lenient rubric")
    model_lists = [tuple(summary.get("models", [])) for summary in summaries]
    if len(set(model_lists)) != 1 or not model_lists[0]:
        raise ValueError("coherence artifacts must contain the same model list")

    by_model = {}
    passes_k4 = []
    passes_k8 = []
    for model_index, model in enumerate(model_lists[0]):
        active_scores = _score_map(active_judge, model)
        k4_scores = _score_map(k4_judge, model)
        k8_scores = _score_map(k8_judge, model)
        model_strata = {}
        for stratum_index, (stratum, stratum_ids) in enumerate(strata.items()):
            if stratum == "all":
                stratum_seed = args.seed + model_index * 10
            else:
                stratum_seed = (
                    args.seed + 1_000 + model_index * 100 + stratum_index * 10
                )
            model_strata[stratum] = {
                "active_vs_k4": _paired(
                    k4_scores,
                    active_scores,
                    required_ids=stratum_ids,
                    iterations=args.iterations,
                    seed=stratum_seed,
                    noninferiority_margin=args.noninferiority_margin,
                ),
                "active_vs_k8": _paired(
                    k8_scores,
                    active_scores,
                    required_ids=stratum_ids,
                    iterations=args.iterations,
                    seed=stratum_seed + 1,
                    noninferiority_margin=args.noninferiority_margin,
                ),
            }
        versus_k4 = model_strata["all"]["active_vs_k4"]
        versus_k8 = model_strata["all"]["active_vs_k8"]
        passes_k4.append(bool(versus_k4["passes_noninferiority"]))
        passes_k8.append(bool(versus_k8["passes_noninferiority"]))
        by_model[model] = {
            "active_vs_k4": versus_k4,
            "active_vs_k8": versus_k8,
            "strata": model_strata,
        }

    result = {
        "schema_version": 1,
        "active_results": str(args.active_results),
        "active_judge": str(args.active_judge),
        "k4_judge": str(args.k4_judge),
        "k8_judge": str(args.k8_judge),
        "bootstrap": {
            "iterations": args.iterations,
            "seed": args.seed,
            "unit": "prompt",
        },
        "models": list(model_lists[0]),
        "dev_indices": (
            str(args.dev_indices) if args.dev_indices is not None else None
        ),
        "by_model": by_model,
        "decision": {
            "all_judges_noninferior_to_k4": all(passes_k4),
            "all_judges_noninferior_to_k8": all(passes_k8),
            "noninferiority_margin_points": args.noninferiority_margin,
            "note": (
                "When dev_indices is present, the selected development stratum "
                "and untouched complement are reported separately; automatic "
                "judge scores remain a sensitivity analysis."
                if args.dev_indices is not None
                else "This is a fixed development sensitivity analysis."
            ),
        },
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
