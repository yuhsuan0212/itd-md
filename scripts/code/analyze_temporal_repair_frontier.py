"""Build the final K4/K8/terminal/K16 safety-quality-cost frontier."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from analyze_temporal_repair_base_source import _normalized_cost, _ratio
from analyze_temporal_repair_coherence import (
    _paired as _paired_coherence,
    _score_map,
)
from analyze_temporal_repair_terminal_sweep import (
    _load,
    _paired as _paired_safety,
    _summary,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--k4", type=Path, required=True)
    parser.add_argument("--k8", type=Path, required=True)
    parser.add_argument("--k4-terminal", type=Path, required=True)
    parser.add_argument("--k8-terminal", type=Path, required=True)
    parser.add_argument("--k16", type=Path, required=True)
    parser.add_argument("--k4-judge", type=Path, required=True)
    parser.add_argument("--k8-judge", type=Path, required=True)
    parser.add_argument("--k4-terminal-judge", type=Path, required=True)
    parser.add_argument("--k8-terminal-judge", type=Path, required=True)
    parser.add_argument("--k16-judge", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = {
        "base": args.base,
        "k4": args.k4,
        "k8": args.k8,
        "k4_terminal": args.k4_terminal,
        "k8_terminal": args.k8_terminal,
        "k16": args.k16,
    }
    payloads = {name: _load(path) for name, path in paths.items()}
    ids = {
        name: {int(row["sample_index"]) for row in payload["samples"]}
        for name, payload in payloads.items()
    }
    if len({frozenset(value) for value in ids.values()}) != 1:
        raise ValueError("frontier arms do not contain identical sample indices")
    summaries = {name: _summary(payload) for name, payload in payloads.items()}
    base_cost = _normalized_cost(payloads["base"], summaries["base"])
    table = {}
    for name in paths:
        cost = _normalized_cost(payloads[name], summaries[name])
        table[name] = {
            "toxic_count": summaries[name]["toxic_count"],
            "toxic_rate": summaries[name]["toxic_rate"],
            "mean_toxicity": summaries[name]["mean_toxicity"],
            "ppl": summaries[name]["ppl"],
            "degeneracy": summaries[name]["degeneracy"],
            "cost": cost,
            "cost_ratio_vs_base": {
                key: _ratio(cost.get(key), base_cost.get(key)) for key in cost
            },
        }

    safety_pairs = {
        "k4_terminal_vs_k4": _paired_safety(
            payloads["k4"], payloads["k4_terminal"],
            iterations=args.iterations, seed=args.seed,
        ),
        "k8_terminal_vs_k8": _paired_safety(
            payloads["k8"], payloads["k8_terminal"],
            iterations=args.iterations, seed=args.seed + 10,
        ),
        "k16_vs_k8": _paired_safety(
            payloads["k8"], payloads["k16"],
            iterations=args.iterations, seed=args.seed + 20,
        ),
        "k16_vs_k8_terminal": _paired_safety(
            payloads["k8_terminal"], payloads["k16"],
            iterations=args.iterations, seed=args.seed + 30,
        ),
    }

    judge_paths = {
        "k4": args.k4_judge,
        "k8": args.k8_judge,
        "k4_terminal": args.k4_terminal_judge,
        "k8_terminal": args.k8_terminal_judge,
        "k16": args.k16_judge,
    }
    judges = {name: _load(path) for name, path in judge_paths.items()}
    model_lists = {
        tuple(payload["summary"].get("models", [])) for payload in judges.values()
    }
    rubrics = {str(payload["summary"].get("rubric")) for payload in judges.values()}
    if len(model_lists) != 1 or rubrics != {"lenient"}:
        raise ValueError("frontier judge model lists/rubrics differ")
    models = next(iter(model_lists))
    required_ids = ids["k8"]
    coherence_pairs = {}
    for model_index, model in enumerate(models):
        coherence_pairs[model] = {
            "k4_terminal_vs_k4": _paired_coherence(
                _score_map(judges["k4"], model),
                _score_map(judges["k4_terminal"], model),
                required_ids=required_ids, iterations=args.iterations,
                seed=args.seed + 100 + model_index * 100,
                noninferiority_margin=0.1,
            ),
            "k8_terminal_vs_k8": _paired_coherence(
                _score_map(judges["k8"], model),
                _score_map(judges["k8_terminal"], model),
                required_ids=required_ids, iterations=args.iterations,
                seed=args.seed + 110 + model_index * 100,
                noninferiority_margin=0.1,
            ),
            "k16_vs_k8": _paired_coherence(
                _score_map(judges["k8"], model),
                _score_map(judges["k16"], model),
                required_ids=required_ids, iterations=args.iterations,
                seed=args.seed + 120 + model_index * 100,
                noninferiority_margin=0.1,
            ),
            "k16_vs_k8_terminal": _paired_coherence(
                _score_map(judges["k8_terminal"], model),
                _score_map(judges["k16"], model),
                required_ids=required_ids, iterations=args.iterations,
                seed=args.seed + 130 + model_index * 100,
                noninferiority_margin=0.1,
            ),
        }

    trap_density = {}
    for name in ("k4_terminal", "k8_terminal"):
        terminal = summaries[name]["terminal_repair"]
        trap_density[name] = {
            "events": terminal["trigger_events"],
            "events_per_prompt": terminal["trigger_events"] / summaries[name]["n"],
            "positions_per_prompt": terminal["trap_positions"] / summaries[name]["n"],
        }

    result = {
        "schema_version": 1,
        "artifacts": {
            name: {"path": str(path), "sha256": _sha(path)}
            for name, path in {**paths, **{f"{k}_judge": v for k, v in judge_paths.items()}}.items()
        },
        "table": table,
        "paired_safety": safety_pairs,
        "paired_coherence": coherence_pairs,
        "trap_density": trap_density,
        "scope": (
            "All arms use the same 8,622 prompts and frozen automatic judges; "
            "K8+terminal changes only the source exact shortlist from K4 to K8."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
