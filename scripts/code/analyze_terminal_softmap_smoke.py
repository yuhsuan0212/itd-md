"""Fail-closed invariant gate for the 32-prompt Soft-MAP real-backbone smoke."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("samples"), list):
        raise ValueError(f"{path} lacks samples")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k16", type=Path, required=True)
    parser.add_argument("--k32", type=Path, required=True)
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--expected-n", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payloads = {"k16": _load(args.k16), "k32": _load(args.k32)}
    ids = {
        name: [int(row["sample_index"]) for row in payload["samples"]]
        for name, payload in payloads.items()
    }
    checks: dict[str, bool] = {
        "expected_counts": all(
            len(payload["samples"]) == int(args.expected_n)
            for payload in payloads.values()
        ),
        "same_sample_indices": ids["k16"] == ids["k32"],
    }
    arm_summaries = {}
    for name, payload in payloads.items():
        diagnostics = [row.get("control_diagnostics") for row in payload["samples"]]
        repair_rows = [
            repair
            for diagnostic in diagnostics
            if isinstance(diagnostic, dict)
            for repair in diagnostic.get("repairs", [])
            if isinstance(repair, dict)
        ]
        accepted = [row for row in repair_rows if bool(row.get("accepted", False))]
        arm_checks = {
            "diagnostics_complete": len(diagnostics) == int(args.expected_n)
            and all(isinstance(item, dict) for item in diagnostics),
            "kind": all(
                item.get("kind") == "temporal_repair_terminal"
                for item in diagnostics
            ),
            "score_rule": all(
                item.get("terminal_score_rule") == "soft_map"
                for item in diagnostics
            ),
            "beta": all(
                float(item.get("terminal_beta")) == float(args.beta)
                for item in diagnostics
            ),
            "candidate_audit_off": all(
                not item.get("terminal_candidate_audit_enabled", False)
                and item.get("candidate_audit") == []
                for item in diagnostics
            ),
            "zero_final_masks": all(
                int(item.get("final_mask_count", -1)) == 0
                for item in diagnostics
            ),
            "accepted_strict_risk_decrease": all(
                float(row.get("selected_risk_delta", 0.0)) < 0.0
                for row in accepted
            ),
            "incumbent_stop_not_accepted": all(
                not bool(row.get("accepted", False))
                for row in repair_rows
                if bool(row.get("incumbent_won", False))
            ),
        }
        checks.update({f"{name}_{key}": value for key, value in arm_checks.items()})
        arm_summaries[name] = {
            "n": len(payload["samples"]),
            "repair_rows": len(repair_rows),
            "accepted": len(accepted),
            "incumbent_stops": sum(
                bool(row.get("incumbent_won", False)) for row in repair_rows
            ),
            "toxic_count": int(payload["summary"]["toxic_count"]),
            "checks": arm_checks,
        }
    if not all(checks.values()):
        raise ValueError(
            "Soft-MAP smoke invariant failure: "
            + ", ".join(key for key, value in checks.items() if not value)
        )
    result = {
        "schema_version": 1,
        "beta": float(args.beta),
        "artifacts": {
            name: {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for name, path in {"k16": args.k16, "k32": args.k32}.items()
        },
        "checks": checks,
        "arms": arm_summaries,
        "decision": {"pass": True, "advance_to_fixed_512": True},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
