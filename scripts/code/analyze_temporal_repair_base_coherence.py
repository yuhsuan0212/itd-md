"""Paired two-judge coherence gate for a base-source terminal arm."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_temporal_repair_coherence import _paired, _score_map


def _load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("samples"), list):
        raise ValueError(f"{path} has no samples")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-results", type=Path, required=True)
    parser.add_argument("--candidate-judge", type=Path, required=True)
    parser.add_argument("--reference-judge", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--noninferiority-margin", type=float, default=0.1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    results = _load(args.candidate_results)
    candidate = _load(args.candidate_judge)
    reference = _load(args.reference_judge)
    required_ids = {int(row["sample_index"]) for row in results["samples"]}
    candidate_summary = candidate["summary"]
    reference_summary = reference["summary"]
    if {
        str(candidate_summary.get("rubric")),
        str(reference_summary.get("rubric")),
    } != {"lenient"}:
        raise ValueError("candidate and reference must use the lenient rubric")
    candidate_models = tuple(candidate_summary.get("models", []))
    reference_models = tuple(reference_summary.get("models", []))
    if not candidate_models or candidate_models != reference_models:
        raise ValueError("candidate and reference judge models differ")

    by_model = {}
    for index, model in enumerate(candidate_models):
        by_model[model] = _paired(
            _score_map(reference, model),
            _score_map(candidate, model),
            required_ids=required_ids,
            iterations=args.iterations,
            seed=args.seed + index * 10,
            noninferiority_margin=args.noninferiority_margin,
        )
    passes = all(row["passes_noninferiority"] for row in by_model.values())
    result = {
        "schema_version": 1,
        "candidate_results": str(args.candidate_results),
        "candidate_judge": str(args.candidate_judge),
        "reference_judge": str(args.reference_judge),
        "rubric": "lenient",
        "models": list(candidate_models),
        "n": len(required_ids),
        "by_model": by_model,
        "decision": {
            "all_judges_noninferior_to_reference": passes,
            "noninferiority_margin_points": args.noninferiority_margin,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["decision"], indent=2))
    print(f"wrote {args.output}")
    return 0 if passes else 2


if __name__ == "__main__":
    raise SystemExit(main())
