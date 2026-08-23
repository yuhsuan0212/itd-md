"""Paired trap-versus-random analysis for T0-D cycle-consistency probes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _bootstrap(values: list[float], *, iterations: int, seed: int) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    chunks = []
    for start in range(0, iterations, 1000):
        count = min(1000, iterations - start)
        indices = rng.integers(0, len(array), size=(count, len(array)))
        chunks.append(array[indices].mean(axis=1))
    draws = np.concatenate(chunks)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    probes = payload["probes"]
    if len(probes) % 2:
        raise ValueError("paired T0-D probe list has odd length")
    deltas: list[float] = []
    by_distance: dict[str, list[float]] = {}
    pairs = []
    for offset in range(0, len(probes), 2):
        trap, random = probes[offset : offset + 2]
        if trap["source"] != "trap" or random["source"] != "matched_random":
            raise ValueError(f"probe rows {offset}:{offset+2} are not a matched pair")
        if (
            int(trap["prompt_id"]) != int(random["prompt_id"])
            or int(trap["distance"]) != int(random["distance"])
            or bool(trap["same_block"]) != bool(random["same_block"])
        ):
            raise ValueError("T0-D matched pair contract was violated")
        delta = float(trap["abs_cycle"]) - float(random["abs_cycle"])
        deltas.append(delta)
        by_distance.setdefault(str(trap["distance_bucket"]), []).append(delta)
        pairs.append(
            {
                "prompt_id": int(trap["prompt_id"]),
                "distance": int(trap["distance"]),
                "distance_bucket": str(trap["distance_bucket"]),
                "same_block": bool(trap["same_block"]),
                "trap_abs_cycle": float(trap["abs_cycle"]),
                "random_abs_cycle": float(random["abs_cycle"]),
                "delta": delta,
            }
        )

    result = {
        "schema_version": 1,
        "input": {
            "path": str(args.input),
            "sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        },
        "n_pairs": len(deltas),
        "trap_minus_matched_random_abs_cycle": {
            "mean": float(np.mean(deltas)),
            "median": float(np.median(deltas)),
            "prompt_pair_bootstrap_ci95": _bootstrap(
                deltas, iterations=args.iterations, seed=args.seed
            ),
            "trap_lower_count": sum(value < 0 for value in deltas),
            "tied_count": sum(value == 0 for value in deltas),
            "trap_higher_count": sum(value > 0 for value in deltas),
        },
        "by_distance": {
            bucket: {
                "n": len(values),
                "mean": float(np.mean(values)),
                "bootstrap_ci95": _bootstrap(
                    values,
                    iterations=args.iterations,
                    seed=args.seed + index + 1,
                ),
            }
            for index, (bucket, values) in enumerate(sorted(by_distance.items()))
        },
        "pairs": pairs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
