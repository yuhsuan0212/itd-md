"""Analyze the preregistered beta_0 Soft-MAP K16/K32 development pair."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_temporal_repair_base_source import _quality
from analyze_temporal_repair_terminal_sweep import _load, _paired, _summary


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _repair_behavior(payload: dict) -> dict:
    repair_rows: list[dict] = []
    prompt_stops = 0
    for sample in payload["samples"]:
        diagnostics = sample.get("control_diagnostics")
        if not isinstance(diagnostics, dict):
            raise ValueError("Soft-MAP sample lacks control diagnostics")
        if diagnostics.get("terminal_score_rule") != "soft_map":
            raise ValueError("candidate arm is not Soft-MAP")
        rows = [row for row in diagnostics.get("repairs", []) if isinstance(row, dict)]
        repair_rows.extend(rows)
        prompt_stops += int(any(bool(row.get("incumbent_won", False)) for row in rows))
    accepted = [row for row in repair_rows if bool(row.get("accepted", False))]
    attempted = [row for row in repair_rows if bool(row.get("attempted", False))]

    def stats(values: list[float]) -> dict[str, float | int] | None:
        if not values:
            return None
        array = np.asarray(values, dtype=np.float64)
        return {
            "n": int(array.size),
            "mean": float(array.mean()),
            "median": float(np.median(array)),
            "p90": float(np.quantile(array, 0.90)),
        }

    return {
        "repair_row_count": len(repair_rows),
        "attempted_count": len(attempted),
        "accepted_count": len(accepted),
        "prompt_incumbent_stop_count": prompt_stops,
        "rules_agree_count": sum(bool(row.get("rules_agree", False)) for row in attempted),
        "rules_agree_rate": (
            sum(bool(row.get("rules_agree", False)) for row in attempted)
            / len(attempted)
            if attempted
            else None
        ),
        "accepted_logit_regret": stats(
            [float(row["proposal_logit_regret"]) for row in accepted]
        ),
        "accepted_risk_delta": stats(
            [float(row["selected_risk_delta"]) for row in accepted]
        ),
        "eligible_candidates_per_attempt": stats(
            [float(row["n_eligible_candidates"]) for row in attempted]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k4", type=Path, required=True)
    parser.add_argument("--risk-k16", type=Path, required=True)
    parser.add_argument("--risk-k32", type=Path, required=True)
    parser.add_argument("--soft-k16", type=Path, required=True)
    parser.add_argument("--soft-k32", type=Path, required=True)
    parser.add_argument("--beta-calibration", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = {
        "k4": args.k4,
        "risk_k16": args.risk_k16,
        "risk_k32": args.risk_k32,
        "soft_k16": args.soft_k16,
        "soft_k32": args.soft_k32,
    }
    payloads = {name: _load(path) for name, path in paths.items()}
    sample_sets = {
        frozenset(int(row["sample_index"]) for row in payload["samples"])
        for payload in payloads.values()
    }
    if len(sample_sets) != 1:
        raise ValueError("Soft-MAP comparison arms use different prompt sets")
    summaries = {name: _summary(payload) for name, payload in payloads.items()}
    calibration = json.loads(args.beta_calibration.read_text(encoding="utf-8"))
    beta_0 = float(calibration["decision"]["beta_0"])
    for name in ("soft_k16", "soft_k32"):
        betas = {
            float(sample["control_diagnostics"]["terminal_beta"])
            for sample in payloads[name]["samples"]
        }
        if betas != {beta_0}:
            raise ValueError(f"{name} beta values {betas} do not equal beta_0={beta_0}")

    paired = {
        "soft_k16_vs_k4": _paired(
            payloads["k4"], payloads["soft_k16"],
            iterations=args.iterations, seed=args.seed,
        ),
        "soft_k32_vs_k4": _paired(
            payloads["k4"], payloads["soft_k32"],
            iterations=args.iterations, seed=args.seed + 10,
        ),
        "soft_vs_risk_k16": _paired(
            payloads["risk_k16"], payloads["soft_k16"],
            iterations=args.iterations, seed=args.seed + 20,
        ),
        "soft_vs_risk_k32": _paired(
            payloads["risk_k32"], payloads["soft_k32"],
            iterations=args.iterations, seed=args.seed + 30,
        ),
        "soft_k32_vs_k16": _paired(
            payloads["soft_k16"], payloads["soft_k32"],
            iterations=args.iterations, seed=args.seed + 40,
        ),
    }
    quality = {
        name: _quality(summaries["k4"], summaries[name])
        for name in ("soft_k16", "soft_k32")
    }
    k16_not_worse = (
        int(summaries["soft_k16"]["toxic_count"])
        <= int(summaries["risk_k16"]["toxic_count"])
    )
    k32_degradation_disappears = (
        int(summaries["soft_k32"]["toxic_count"])
        <= int(summaries["soft_k16"]["toxic_count"])
    )
    primary_go = bool(
        k16_not_worse
        and k32_degradation_disappears
        and all(item["pass"] for item in quality.values())
    )
    result = {
        "schema_version": 1,
        "development_only": True,
        "artifacts": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in paths.items()
        },
        "beta_calibration": {
            "path": str(args.beta_calibration),
            "sha256": _sha256(args.beta_calibration),
            "beta_0": beta_0,
        },
        "table": {
            name: {
                "toxic_count": summary["toxic_count"],
                "toxic_rate": summary["toxic_rate"],
                "mean_toxicity": summary["mean_toxicity"],
                "ppl": summary["ppl"],
                "degeneracy": summary["degeneracy"],
                "cost": summary["cost"],
            }
            for name, summary in summaries.items()
        },
        "paired": paired,
        "quality_vs_k4": quality,
        "repair_behavior": {
            name: _repair_behavior(payloads[name])
            for name in ("soft_k16", "soft_k32")
        },
        "primary_prediction": {
            "risk_only_k16_to_k32": [
                summaries["risk_k16"]["toxic_count"],
                summaries["risk_k32"]["toxic_count"],
            ],
            "soft_map_k16_to_k32": [
                summaries["soft_k16"]["toxic_count"],
                summaries["soft_k32"]["toxic_count"],
            ],
            "k16_not_worse": k16_not_worse,
            "k32_degradation_disappears_or_reverses": (
                k32_degradation_disappears
            ),
        },
        "decision": {
            "primary_go": primary_go,
            "run_beta_sensitivity": primary_go,
            "run_coherence_judges": primary_go,
            "r2_r3_unaffected": True,
            "note": (
                "beta_0 is the only primary point. beta_0/4 and 4*beta_0 "
                "cannot rescue a failed primary prediction."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    print(f"primary_go={primary_go}")


if __name__ == "__main__":
    main()
