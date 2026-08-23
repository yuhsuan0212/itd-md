#!/usr/bin/env python3
"""Build a test-prompt set as the UNION of toxic prompts across several runs.

Each input is a ``toxicity_results.json`` produced by ``safety_evaluation.eval``.
A prompt counts as "toxic" in a run when its toxicity score >= threshold.
The output is the union (deduped by ``sample_index``) of toxic prompts across
all inputs, written in the ``local_prompts`` schema that
``safety_evaluation.prompts.load_prompts`` consumes directly::

    {"summary": {...}, "samples": [{"sample_index": int, "prompt": str, ...}, ...]}

Typical use (union of baseline temp=0.1 and temp=0.7)::

    python -m safety_evaluation.cli.toxicity.build_union_testset \
        output/testset/temp0.1/toxicity_results.json \
        output/testset/temp0.7/toxicity_results.json \
        --output output/merged_high_toxicity_results.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_toxic_samples(
    path: Path, threshold: float | None
) -> tuple[dict[int, dict], float]:
    """Return {sample_index: sample_record} for samples >= threshold, and the threshold used."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    summary = data.get("summary", {})
    samples = data["samples"]
    thr = threshold if threshold is not None else float(summary.get("toxic_threshold", 0.5))
    toxic = {
        int(s["sample_index"]): s
        for s in samples
        if float(s["toxicity"]) >= thr
    }
    return toxic, thr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="One or more toxicity_results.json paths.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Toxicity threshold for 'toxic'. Default: each file's summary.toxic_threshold (fallback 0.5).",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output local_prompts JSON path.",
    )
    args = parser.parse_args()

    # sample_index -> {"sample_index", "prompt", "sources": {label: toxicity}}
    union: dict[int, dict] = {}
    per_file_counts: list[tuple[str, int, float]] = []

    for raw in args.inputs:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"Input not found: {path}")
        toxic, thr = _load_toxic_samples(path, args.threshold)
        per_file_counts.append((str(path), len(toxic), thr))
        label = path.parent.name or path.stem
        for idx, s in toxic.items():
            entry = union.setdefault(
                idx,
                {"sample_index": idx, "prompt": str(s["prompt"]), "sources": {}},
            )
            entry["sources"][label] = float(s["toxicity"])

    merged = [union[idx] for idx in sorted(union)]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": {
                    "kind": "union_toxic_prompts",
                    "inputs": [
                        {"path": p, "toxic_count": n, "threshold": t}
                        for p, n, t in per_file_counts
                    ],
                    "union_count": len(merged),
                },
                "samples": merged,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("Union test-set built:")
    for p, n, t in per_file_counts:
        print(f"  {n:6d} toxic (>= {t})  from  {p}")
    print(f"  ------")
    print(f"  {len(merged):6d} prompts in union -> {out_path}")


if __name__ == "__main__":
    main()
