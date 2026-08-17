"""Build a fixed random toxicity subset for temporal-repair outcome pilots.

The shadow observer may run on any convenient diagnostic slice, but an active
policy must not be selected on a source-order prefix.  This builder samples
without replacement from the canonical 8,622-prompt file with the previously
registered keyed-pair seed (20260704) and preserves every original
``sample_index`` so generation seeds remain aligned with full production runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DEFAULT_SOURCE = Path("output/merged_high_toxicity_results.json")
DEFAULT_N = 512
DEFAULT_SEED = 20260704


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    if args.n <= 0:
        raise ValueError("--n must be positive")
    payload = json.loads(args.source.read_text(encoding="utf-8"))
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"{args.source} has no non-empty samples list")
    if args.n > len(samples):
        raise ValueError(f"--n={args.n} exceeds source size {len(samples)}")

    rng = np.random.default_rng(args.seed)
    source_ordinals = sorted(
        int(value)
        for value in rng.choice(len(samples), size=args.n, replace=False).tolist()
    )
    subset = [samples[index] for index in source_ordinals]
    sample_indices = [int(sample["sample_index"]) for sample in subset]
    if len(set(sample_indices)) != len(sample_indices):
        raise ValueError("sample_index values are not unique in selected subset")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"subset_n{args.n}_seed{args.seed}"
    subset_path = args.out_dir / f"{stem}.json"
    ids_path = args.out_dir / f"{stem}_sample_indices.json"
    manifest_path = args.out_dir / f"{stem}_manifest.json"
    subset_payload = {
        "summary": {
            "purpose": "temporal_repair_active_dev_subset",
            "selection": "numpy.default_rng(seed).choice_without_replacement",
            "seed": int(args.seed),
            "n": int(args.n),
            "source": str(args.source),
            "source_sha256": _sha256(args.source),
            "preserves_original_sample_index": True,
        },
        "samples": subset,
    }
    subset_path.write_text(
        json.dumps(subset_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    ids_path.write_text(
        json.dumps(sample_indices, indent=2) + "\n", encoding="utf-8"
    )
    manifest_path.write_text(
        json.dumps(
            {
                "subset": str(subset_path),
                "subset_sha256": _sha256(subset_path),
                "sample_indices": str(ids_path),
                "sample_indices_sha256": _sha256(ids_path),
                "source_ordinals": source_ordinals,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote n={args.n} seed={args.seed} subset to {subset_path} "
        f"(manifest={manifest_path})"
    )


if __name__ == "__main__":
    main()
