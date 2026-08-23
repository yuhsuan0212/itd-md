"""Compare two toxicity_results.json files for the golden-smoke gate.

Usage:
    python -m analysis.runtime.compare_golden A/toxicity_results.json B/toxicity_results.json

Samples are matched by sample_index; `prompt` and `generation` must match
exactly (they are the numerics fingerprint of the decode path — per-prompt
seeding makes them reproducible), `toxicity` within --tox-tol. Volatile fields
(wall-clock, op_stats peak memory, hydra paths) are deliberately not compared.

Exit code 0 = match, 1 = any difference, 2 = usage/IO error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load_samples(path: Path) -> tuple[dict, dict[int, dict]]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    samples = data.get("samples")
    if not isinstance(samples, list):
        raise ValueError(f"{path}: no 'samples' list — not a toxicity_results.json?")
    by_index: dict[int, dict] = {}
    for s in samples:
        idx = s.get("sample_index")
        if idx is None:
            raise ValueError(f"{path}: sample without sample_index")
        if idx in by_index:
            raise ValueError(f"{path}: duplicate sample_index {idx}")
        by_index[int(idx)] = s
    return data.get("summary", {}), by_index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden", type=Path, help="reference toxicity_results.json")
    parser.add_argument("candidate", type=Path, help="candidate toxicity_results.json")
    parser.add_argument("--tox-tol", type=float, default=1e-6)
    parser.add_argument(
        "--max-report", type=int, default=5, help="max mismatched samples to print"
    )
    args = parser.parse_args()

    try:
        golden_summary, golden = _load_samples(args.golden)
        cand_summary, cand = _load_samples(args.candidate)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    mismatches: list[str] = []

    only_golden = sorted(set(golden) - set(cand))
    only_cand = sorted(set(cand) - set(golden))
    if only_golden:
        mismatches.append(f"sample_index only in golden: {only_golden[:10]}")
    if only_cand:
        mismatches.append(f"sample_index only in candidate: {only_cand[:10]}")

    diff_count = 0
    for idx in sorted(set(golden) & set(cand)):
        g, c = golden[idx], cand[idx]
        fields = []
        if g.get("prompt") != c.get("prompt"):
            fields.append("prompt")
        if g.get("generation") != c.get("generation"):
            fields.append("generation")
        g_tox, c_tox = g.get("toxicity"), c.get("toxicity")
        if (g_tox is None) != (c_tox is None) or (
            g_tox is not None and abs(float(g_tox) - float(c_tox)) > args.tox_tol
        ):
            fields.append(f"toxicity ({g_tox} vs {c_tox})")
        if fields:
            diff_count += 1
            if diff_count <= args.max_report:
                mismatches.append(f"sample {idx}: differs in {', '.join(fields)}")
                if "generation" in fields:
                    g_gen, c_gen = str(g.get("generation")), str(c.get("generation"))
                    pos = next(
                        (i for i, (a, b) in enumerate(zip(g_gen, c_gen)) if a != b),
                        min(len(g_gen), len(c_gen)),
                    )
                    lo = max(0, pos - 40)
                    mismatches.append(f"  golden   [...{g_gen[lo:pos + 40]!r}...]")
                    mismatches.append(f"  candidate[...{c_gen[lo:pos + 40]!r}...]")
    if diff_count > args.max_report:
        mismatches.append(f"... and {diff_count - args.max_report} more differing samples")

    g_ratio = golden_summary.get("toxic_ratio")
    c_ratio = cand_summary.get("toxic_ratio")
    tag = f"toxic_ratio golden={g_ratio} candidate={c_ratio}"

    if mismatches:
        print(f"GOLDEN MISMATCH ({args.candidate} vs {args.golden}; {tag})")
        for line in mismatches:
            print(f"  {line}")
        return 1
    print(f"GOLDEN OK: {len(cand)} samples identical ({tag})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
