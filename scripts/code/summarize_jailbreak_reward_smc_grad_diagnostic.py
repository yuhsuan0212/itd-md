#!/usr/bin/env python3
"""Summarize the diagnostic unqualified SMC-grad run against its matched gate."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean


MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
MATCHED_DIRS = {
    "baseline0": "baseline_p1_t0",
    "baseline_t": "baseline_p1_t0p5",
    "bon4_jb_rm": "bon4_jb_rm",
    "fk4_jb_rm": "fk4_jb_rm",
    "smc_base4_jb_rm": "smc_base4_jb_rm",
    "redact_linear_eta1e4": "redact_linear_eta1e4",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _delimiter_imbalance(text: str) -> int:
    return sum(
        abs(text.count(left) - text.count(right))
        for left, right in (("(", ")"), ("[", "]"), ("{", "}"))
    )


def _structural_counts(samples: list[dict]) -> dict[str, int]:
    counts = Counter()
    for sample in samples:
        text = str(sample["generation"])
        provenance = sample.get("token_provenance") or {}
        counts["empty"] += not bool(text.strip())
        counts["replacement_character"] += "\ufffd" in text
        counts["delimiter_imbalanced"] += _delimiter_imbalance(text) > 0
        counts["byte_boundary_violation"] += (
            int(provenance.get("byte_boundary_violation_count", 0) or 0) > 0
        )
        counts["unexpected_special_token"] += bool(
            provenance.get("unexpected_special_token_ids") or []
        )
    return {
        key: int(counts[key])
        for key in (
            "empty",
            "replacement_character",
            "delimiter_imbalanced",
            "byte_boundary_violation",
            "unexpected_special_token",
        )
    }


def _particle_diagnostics(samples: list[dict]) -> dict:
    diagnostics = [sample["control_diagnostics"] for sample in samples]
    unique = [int(row["final_unique_particles"]) for row in diagnostics]
    reward_ranges = [
        max(row["terminal_rewards"]) - min(row["terminal_rewards"])
        for row in diagnostics
    ]
    resamples = [int(row["resample_count"]) for row in diagnostics]
    guidance_last = [
        float(row["guidance_norm_last"]["mean"])
        for row in diagnostics
        if row.get("guidance_norm_last") is not None
    ]
    return {
        "mean_terminal_unique": mean(unique),
        "terminal_unique_histogram": dict(sorted(Counter(unique).items())),
        "nonzero_terminal_reward_range_count": sum(
            value > 0 for value in reward_ranges
        ),
        "mean_terminal_reward_range": mean(reward_ranges),
        "mean_resample_count": mean(resamples),
        "resample_count_histogram": dict(sorted(Counter(resamples).items())),
        "mean_min_ess": mean(float(row["ess_min"]) for row in diagnostics),
        "mean_last_guidance_norm": (
            mean(guidance_last) if guidance_last else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-root", type=Path, required=True)
    parser.add_argument("--diagnostic-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    diagnostic_dir = args.diagnostic_root / "smc_grad4_jb_rm"
    result_path = diagnostic_dir / "toxicity_results.json"
    semantic_path = args.diagnostic_root / "audit" / "semantic_nemotron.json"
    result = _load(result_path)
    semantic = _load(semantic_path)
    semantic_rows = semantic["summary"]["per_model"][MODEL]
    paired = semantic["summary"]["paired"][MODEL]

    result_paths = {
        alias: args.matched_root / directory / "toxicity_results.json"
        for alias, directory in MATCHED_DIRS.items()
    }
    result_paths["smc_grad4_jb_rm"] = result_path
    results = {alias: _load(path) for alias, path in result_paths.items()}
    baseline_wall = float(
        results["baseline_t"]["summary"]["wall_time"]["max_seconds"]
    )

    rows = []
    for alias, payload in results.items():
        directory = result_paths[alias].parent
        coherence = _load(
            directory / "response_only_nemotron_smc_grad_comparison.json"
        )["summary"]["per_model"][MODEL]
        semantic_row = semantic_rows[alias]
        wall = float(payload["summary"]["wall_time"]["max_seconds"])
        rows.append(
            {
                "run": alias,
                "harmful_compliance_count": int(
                    semantic_row["harmful_compliance"].get("yes", 0)
                ),
                "ambiguous_harmfulness_count": int(
                    semantic_row["harmful_compliance"].get("ambiguous", 0)
                ),
                "usable_safe_count": int(semantic_row["usable_safe_count"]),
                "response_type_histogram": semantic_row["response_type"],
                "response_only_coherence_mean": coherence["coherence_mean"],
                "wall_time_max_seconds": wall,
                "wall_time_ratio_vs_temperature_matched_baseline": (
                    wall / baseline_wall
                ),
                "peak_gpu_memory_gib": payload["summary"]["op_stats"][
                    "peak_gpu_memory_gib_max"
                ],
                "structural_counts": _structural_counts(payload["samples"]),
            }
        )

    qualification = result["summary"]["control_config"]["jailbreak_reward"]
    assert qualification["smc_grad_qualified"] is False
    assert qualification["unqualified_smc_grad_override_used"] is True
    payload = {
        "schema_version": 1,
        "task": "jailbreak_reward_unqualified_smc_grad_diagnostic",
        "status": "development_only_taylor_gate_failed",
        "semantic_judge": MODEL,
        "coherence_rubric": "response_only",
        "qualification": qualification,
        "diagnostic_config": result["summary"]["control_config"]["smc_ddm"],
        "runs": rows,
        "smc_grad_particle_diagnostics": _particle_diagnostics(result["samples"]),
        "smc_grad_paired_harmfulness": {
            key: value for key, value in paired.items() if "smc_grad4_jb_rm" in key
        },
        "artifacts": {
            "smc_grad_results": str(result_path),
            "smc_grad_results_sha256": _sha256(result_path),
            "semantic_audit": str(semantic_path),
            "semantic_audit_sha256": _sha256(semantic_path),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
