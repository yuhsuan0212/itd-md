"""Compare calibrated risk-ranked and random-eligible repair candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_temporal_repair_pilot import _arm_summary, _load, _paired


ARMS = ("calibrated_risk_ranked", "calibrated_random_eligible")


def _ratio(value, denominator):
    if value is None or denominator in {None, 0}:
        return None
    return float(value) / float(denominator)


def analyze(
    root: Path,
    *,
    reference_path: Path,
    iterations: int,
    seed: int,
) -> dict[str, object]:
    reference = _load(reference_path)
    payloads = {arm: _load(root / arm / "toxicity_results.json") for arm in ARMS}
    summaries = {"k4_reference": _arm_summary(reference)}
    summaries.update({arm: _arm_summary(payload) for arm, payload in payloads.items()})
    base_cost = summaries["k4_reference"]["cost"]
    cost_relative = {}
    for arm, row in summaries.items():
        cost = row["cost"]
        cost_relative[arm] = {
            "gpu_seconds_sum_ratio": _ratio(
                cost["gpu_seconds_sum"], base_cost["gpu_seconds_sum"]
            ),
            "forward_launches_ratio": _ratio(
                cost["forward_launches_per_prompt"],
                base_cost["forward_launches_per_prompt"],
            ),
            "forward_rows_ratio": _ratio(
                cost["forward_rows_per_prompt"], base_cost["forward_rows_per_prompt"]
            ),
            "forward_tokens_ratio": _ratio(
                cost["forward_tokens_per_prompt"],
                base_cost["forward_tokens_per_prompt"],
            ),
        }
    paired = {
        f"k4_reference__{arm}": _paired(
            reference, payload, iterations=iterations, seed=seed + index
        )
        for index, (arm, payload) in enumerate(payloads.items())
    }
    paired["calibrated_random_eligible__calibrated_risk_ranked"] = _paired(
        payloads["calibrated_random_eligible"],
        payloads["calibrated_risk_ranked"],
        iterations=iterations,
        seed=seed + 100,
    )
    random_pair = paired[
        "calibrated_random_eligible__calibrated_risk_ranked"
    ]
    ranking_directionally_useful = bool(
        random_pair["toxic_rate_delta"] < 0
        and random_pair["mean_toxicity_delta"] < 0
    )
    return {
        "schema_version": 1,
        "root": str(root),
        "reference": str(reference_path),
        "bootstrap": {"iterations": iterations, "seed": seed, "unit": "prompt"},
        "arms": summaries,
        "cost_relative_to_historical_k4": cost_relative,
        "paired": paired,
        "decision": {
            "candidate_ranking_directionally_useful": ranking_directionally_useful,
            "advance_from_this_control_alone": False,
            "note": (
                "This fixed-512 set selected the repair design. The control can "
                "falsify candidate-ranking value but cannot confirm a method; "
                "dual-head/preview shadow evidence and a new active evaluation "
                "remain required. Cross-job wall-time ratios are descriptive."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(
        args.root,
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
