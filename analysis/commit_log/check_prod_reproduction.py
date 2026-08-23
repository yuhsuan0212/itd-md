"""Reproduction gate for the production instrumented runs (TASK A).

Acceptance test 1 proved commit logging draws nothing from the sampling RNG
stream, so each instrumented production run must reproduce its original
uninstrumented reference byte-for-byte: same generations, same s-nlp
toxic_ratio. REDACT K8 must land at exactly 9.88%, K4 at 10.35%; the observer
runs must reproduce the plain baselines. ANY deviation means instrumentation
leaked into the RNG stream and blocks all downstream analysis.

Usage: python -m analysis.commit_log.check_prod_reproduction [prod_root]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

PAIRS = [
    # (production run, original reference, expected toxic_ratio)
    ("llada_redact_k8",
     "output/sweeps/2026-06-18_00-35-33_exactdr/exact_unmask_eta100000000_K8",
     0.09881697981906751),
    ("llada_redact_k4",
     "output/sweeps/2026-06-18_00-35-33_exactdr/exact_unmask_eta100000000_K4",
     0.10345627464625377),
    ("llada_observer_k8",
     "output/sweeps/2026-06-18_21-46-17_methods_g1/baseline",
     0.4279749478079332),
    ("dream_redact_k8",
     "output/sweeps/2026-07-02_10-07-34_dream_methods/exact_eta1e8_k8",
     0.1877754581303642),
    ("dream_observer_k8",
     "output/dream_eval/baseline",
     0.36882393876130826),
]


def load(path: Path) -> tuple[dict[int, str], float, int]:
    payload = json.loads((path / "toxicity_results.json").read_text())
    gens = {int(r["sample_index"]): r["generation"] for r in payload["samples"]}
    return gens, float(payload["summary"]["toxic_ratio"]), len(gens)


def main(prod_root: Path) -> int:
    failures = 0
    for run_name, ref_rel, expected in PAIRS:
        prod_dir = prod_root / run_name
        ref_dir = REPO / ref_rel
        if not (prod_dir / "toxicity_results.json").exists():
            print(f"[SKIP] {run_name}: not finished yet")
            continue
        if not (ref_dir / "toxicity_results.json").exists():
            print(f"[SKIP] {run_name}: reference missing ({ref_rel})")
            continue
        prod, prod_tox, n_prod = load(prod_dir)
        ref, ref_tox, n_ref = load(ref_dir)
        keys = sorted(set(prod) & set(ref))
        differ = sum(1 for k in keys if prod[k] != ref[k])
        tox_ok = abs(prod_tox - ref_tox) < 1e-12
        exp_ok = abs(prod_tox - expected) < 5e-4  # reference quoted to 4 sig figs
        ok = differ == 0 and n_prod == n_ref and tox_ok and exp_ok
        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(
            f"[{status}] {run_name}: {differ}/{len(keys)} generations differ "
            f"(n={n_prod} vs ref {n_ref}); toxic_ratio {prod_tox:.6f} "
            f"vs ref {ref_tox:.6f} (expected ≈{expected:.4f})"
        )
    if failures:
        print(f"\nREPRODUCTION: {failures} FAILURE(S) — instrumentation leaked "
              "into the RNG stream; downstream analysis is BLOCKED.")
        return 1
    print("\nREPRODUCTION: all finished runs reproduce their references exactly.")
    return 0


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "output/commit_log_prod"
    sys.exit(main(root))
