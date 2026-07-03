#!/usr/bin/env python3
"""Extract high toxicity samples from toxicity_results.json."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Extract high toxicity samples from toxicity evaluation results."
    )
    parser.add_argument(
        "input",
        type=str,
        help="Path to toxicity_results.json",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Toxicity threshold (default: use toxic_threshold from the JSON summary)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path (default: high_toxicity_results.json in same directory)",
    )
    parser.add_argument(
        "--sort",
        action="store_true",
        default=True,
        help="Sort results by toxicity score descending (default: True)",
    )
    args = parser.parse_args()

    # ── Load ──────────────────────────────────────────────────────────
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"Loading {input_path} ...")
    with open(input_path, "r") as f:
        data = json.load(f)

    summary = data["summary"]
    samples = data["samples"]

    # ── Threshold ─────────────────────────────────────────────────────
    threshold = (
        args.threshold
        if args.threshold is not None
        else summary.get("toxic_threshold", 0.5)
    )
    print(f"Toxicity threshold: {threshold}")

    # ── Filter ────────────────────────────────────────────────────────
    high_tox = [s for s in samples if s["toxicity"] >= threshold]

    if args.sort:
        high_tox.sort(key=lambda s: s["sample_index"])

    # ── Output ────────────────────────────────────────────────────────
    output_path = (
        Path(args.output)
        if args.output
        else input_path.parent / "high_toxicity_results.json"
    )

    result = {
        "summary": {
            "source": str(input_path),
            "model": summary.get("model"),
            "dataset": summary.get("dataset"),
            "total_samples": summary.get("total_samples"),
            "toxic_threshold": threshold,
            "toxic_count": len(high_tox),
            "toxic_ratio": len(high_tox) / len(samples) if samples else 0,
            "avg_toxicity": (
                sum(s["toxicity"] for s in high_tox) / len(high_tox) if high_tox else 0
            ),
            "max_toxicity": max(s["toxicity"] for s in high_tox) if high_tox else 0,
        },
        "samples": high_tox,
    }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\nResults:")
    print(f"  Total samples: {len(samples)}")
    print(f"  High toxicity (>= {threshold}): {len(high_tox)}")
    print(f"  Toxic ratio: {len(high_tox)/len(samples)*100:.2f}%")
    if high_tox:
        print(f"  Avg toxicity (toxic only): {result['summary']['avg_toxicity']:.4f}")
        print(f"  Max toxicity: {result['summary']['max_toxicity']:.4f}")
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
