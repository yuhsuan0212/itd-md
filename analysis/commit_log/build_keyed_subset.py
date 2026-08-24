"""Build a reproducible prompt subset for a keyed-RNG paired comparison.

Sampling preserves each record's ``sample_index`` so per-prompt seeds and
ledger identifiers remain aligned.  Keyed re-pick noise then couples the K=8
and K=4 runs for paired analysis.

Writes a loader-compatible subset and its sorted sample-index list.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SEED = 20260704
N = 2000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="output/merged_high_toxicity_results.json")
    ap.add_argument("--out-dir", default="output/keyed_pair")
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    payload = json.loads(Path(args.source).read_text())
    samples = payload["samples"]
    rng = np.random.default_rng(args.seed)
    idx = sorted(rng.choice(len(samples), size=args.n, replace=False).tolist())
    subset = [samples[i] for i in idx]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "subset_2000.json").write_text(
        json.dumps(
            {
                "summary": {
                    "note": (
                        "fixed 2000-prompt subset for the keyed-RNG coupled "
                        f"pair; rng=numpy default_rng({args.seed}) over "
                        f"{args.source}; sample_index values are preserved"
                    ),
                },
                "samples": subset,
            }
        )
    )
    ids = sorted(int(s["sample_index"]) for s in subset)
    (out_dir / "subset_prompt_ids.json").write_text(json.dumps(ids))
    print(f"wrote {len(subset)} prompts (seed={args.seed}) to {out_dir}")


if __name__ == "__main__":
    main()
