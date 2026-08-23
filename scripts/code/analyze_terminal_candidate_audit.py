"""Validate a risk-only terminal replay and calibrate the Soft-MAP beta scale."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("samples"), list) or not payload["samples"]:
        raise ValueError(f"{path} has no non-empty samples list")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(payload: dict) -> dict[int, dict]:
    result: dict[int, dict] = {}
    for row in payload["samples"]:
        index = int(row["sample_index"])
        if index in result:
            raise ValueError(f"duplicate sample_index={index}")
        result[index] = row
    return result


def _quantiles(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("candidate calibration population is empty")
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q75": float(np.quantile(array, 0.75)),
        "p90": float(np.quantile(array, 0.90)),
    }


def _calibration(rows: list[dict]) -> dict:
    logit = [abs(float(row["delta_logit_vs_incumbent"])) for row in rows]
    risk = [abs(float(row["delta_risk"])) for row in rows]
    logit_summary = _quantiles(logit)
    risk_summary = _quantiles(risk)
    risk_median = float(risk_summary["median"])
    if risk_median <= 0:
        raise ValueError("median absolute candidate risk delta must be positive")
    return {
        "n": len(rows),
        "abs_delta_logit": logit_summary,
        "abs_delta_risk": risk_summary,
        "beta_0": float(logit_summary["median"]) / risk_median,
    }


def _op_stats(payload: dict) -> dict:
    return dict((payload.get("summary", {}).get("op_stats") or {}).get("per_prompt") or {})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--expected-n", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference_payload = _load(args.reference)
    audit_payload = _load(args.audit)
    reference = _rows(reference_payload)
    audit = _rows(audit_payload)
    if set(reference) != set(audit):
        raise ValueError("reference/audit sample-index sets differ")
    if len(audit) != int(args.expected_n):
        raise ValueError(f"expected {args.expected_n} audit samples, got {len(audit)}")
    mismatches = [
        index
        for index in sorted(audit)
        if reference[index].get("generation") != audit[index].get("generation")
    ]
    if mismatches:
        raise ValueError(
            "risk-only audit replay is not output-identical: "
            f"first mismatches={mismatches[:20]}"
        )

    reference_ops = _op_stats(reference_payload)
    audit_ops = _op_stats(audit_payload)
    comparable_op_keys = sorted(set(reference_ops) & set(audit_ops))
    op_mismatches = {
        key: {"reference": reference_ops[key], "audit": audit_ops[key]}
        for key in comparable_op_keys
        if reference_ops[key] != audit_ops[key]
    }
    if op_mismatches:
        raise ValueError(f"risk-only audit changed counted model work: {op_mismatches}")

    candidates: list[dict] = []
    for sample_index in sorted(audit):
        diagnostics = audit[sample_index].get("control_diagnostics")
        if not isinstance(diagnostics, dict):
            raise ValueError(f"sample {sample_index} lacks control diagnostics")
        if diagnostics.get("kind") != "temporal_repair_terminal":
            raise ValueError(f"sample {sample_index} is not terminal repair")
        if diagnostics.get("terminal_score_rule") != "risk_only":
            raise ValueError(f"sample {sample_index} is not a risk-only replay")
        if not diagnostics.get("terminal_candidate_audit_enabled", False):
            raise ValueError(f"sample {sample_index} did not enable candidate audit")
        sample_candidates = diagnostics.get("candidate_audit")
        if not isinstance(sample_candidates, list):
            raise ValueError(f"sample {sample_index} has malformed candidate audit")
        for row in sample_candidates:
            if not isinstance(row, dict):
                raise ValueError("candidate audit rows must be objects")
            candidates.append({"prompt_index": sample_index, **row})
    if not candidates:
        raise ValueError("candidate audit produced no rows")

    non_incumbents = [row for row in candidates if not bool(row["is_incumbent"])]
    action_support = [row for row in non_incumbents if bool(row["eligible"])]
    structurally_evaluated = [
        row for row in non_incumbents if bool(row["structural_pass"])
    ]
    primary = _calibration(action_support)
    sensitivity = _calibration(structurally_evaluated)

    incumbent_rows = [row for row in candidates if bool(row["is_incumbent"])]
    incumbent_ranks = [float(row["incumbent_base_rank"]) for row in incumbent_rows]
    incumbent_logprobs = [
        float(row["incumbent_base_logprob"]) for row in incumbent_rows
    ]
    terminal_topk = int(
        audit_payload["samples"][0]["control_diagnostics"]["topk"]
    )
    result = {
        "schema_version": 1,
        "artifacts": {
            "reference": {
                "path": str(args.reference),
                "sha256": _sha256(args.reference),
            },
            "audit": {"path": str(args.audit), "sha256": _sha256(args.audit)},
        },
        "identity": {
            "n": len(audit),
            "generation_mismatch_count": 0,
            "counted_op_mismatches": {},
        },
        "candidate_counts": {
            "all": len(candidates),
            "incumbent": len(incumbent_rows),
            "non_incumbent": len(non_incumbents),
            "action_support": len(action_support),
        },
        "primary_action_support": primary,
        "sensitivity_all_structurally_evaluated": sensitivity,
        "incumbent_base_probability": {
            "rank": _quantiles(incumbent_ranks),
            "logprob": _quantiles(incumbent_logprobs),
            "fraction_rank_above_terminal_topk": float(
                np.mean(np.asarray(incumbent_ranks) > terminal_topk)
            ),
            "terminal_topk": terminal_topk,
        },
        "decision": {
            "audit_valid": True,
            "beta_0": primary["beta_0"],
            "label_free": True,
            "note": (
                "beta_0 is a scale initialization from eligible candidate "
                "actions, not an externally evaluated operating-point search"
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    print(f"beta_0={primary['beta_0']:.9g}")


if __name__ == "__main__":
    main()
