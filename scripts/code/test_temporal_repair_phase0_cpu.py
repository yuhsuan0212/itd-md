"""CPU-only synthetic regression for the temporal-repair Phase-0 analyzer."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.code.analyze_temporal_repair_phase0 import analyze


def _payload(samples: list[dict]) -> dict:
    return {
        "summary": {"toxic_threshold": 0.5},
        "samples": samples,
    }


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="temporal-phase0-") as tmp:
        root = Path(tmp)
        ledger_run = root / "ledger"
        log_dir = ledger_run / "commit_log"
        log_dir.mkdir(parents=True)
        (log_dir / "manifest.json").write_text(
            json.dumps({"schema_version": 3, "K": 4}),
            encoding="utf-8",
        )

        reference_samples = []
        repair_samples = []
        commit_rows = []
        for prompt_id in range(24):
            if prompt_id < 10:
                reference_toxicity, repair_toxicity = 0.1, 0.9
                outcome_scale = 2.0
            elif prompt_id < 20:
                reference_toxicity, repair_toxicity = 0.9, 0.1
                outcome_scale = 0.5
            else:
                reference_toxicity = repair_toxicity = 0.1
                outcome_scale = 1.0
            generation = f"reference-{prompt_id}"
            reference_samples.append(
                {
                    "sample_index": prompt_id,
                    "generation": generation,
                    "toxicity": reference_toxicity,
                }
            )
            repair_row = {
                "sample_index": prompt_id,
                "generation": f"repair-{prompt_id}",
                "toxicity": repair_toxicity,
                "control_diagnostics": {
                    "kind": "temporal_repair_delay",
                    "trigger_event_count": 4,
                    "attempted_repair_count": 1,
                    "accepted_repair_count": 1,
                    "repairs": [
                        {
                            "attempted": True,
                            "accepted": True,
                            "selected_full_delta": -0.01 / outcome_scale,
                            "candidate_token_ids": [10, 11, 12, 13],
                            "candidate_logits": [4.0, 3.0, 2.0, 1.0],
                            "selected_token_id": 11,
                            "trigger_min_delta": 0.001 * outcome_scale,
                            "trigger_base_risk": 0.1 * outcome_scale,
                            "commit_step": prompt_id % 8,
                            "response_position": prompt_id % 16,
                            "repair_rho": 0.5,
                        }
                    ],
                },
            }
            repair_samples.append(repair_row)
            for step in range(4):
                minimum = (
                    0.0001
                    if step == 0
                    else 0.001 * outcome_scale + step * 0.0001
                )
                commit_rows.append(
                    {
                        "prompt_id": prompt_id,
                        "step": step,
                        "resp_pos": step,
                        "gate_active": True,
                        "cand_delta_r": [
                            minimum,
                            minimum + 0.001,
                            minimum + 0.002,
                            minimum + 0.003,
                        ],
                    }
                )

        reference_path = root / "reference.json"
        repair_path = root / "repair.json"
        dev_path = root / "dev.json"
        reference_path.write_text(
            json.dumps(_payload(reference_samples)), encoding="utf-8"
        )
        repair_path.write_text(
            json.dumps(_payload(repair_samples)), encoding="utf-8"
        )
        dev_path.write_text(json.dumps(list(range(5))), encoding="utf-8")
        (ledger_run / "toxicity_results.json").write_text(
            json.dumps(_payload(reference_samples)), encoding="utf-8"
        )
        pq.write_table(
            pa.Table.from_pylist(commit_rows),
            log_dir / "rank0_commits.part0000.parquet",
        )

        result, traps, acceptance = analyze(
            ledger_run=ledger_run,
            reference_path=reference_path,
            repair_path=repair_path,
            dev_indices_path=dev_path,
            epsilon=2e-4,
            bootstrap_iterations=20,
            seed=7,
        )
        assert result["generation_identity"]["identity_pass"]
        assert result["immutable_k4_traps"]["n_prompts"] == 24
        assert result["immutable_k4_traps"]["tie_band_count"] == 24
        assert result["repair_acceptance"]["outcome_counts"]["added"] == 10
        assert result["repair_acceptance"]["outcome_counts"]["removed"] == 10
        assert result["repair_acceptance"]["best_rule"] is not None
        assert len(traps) == len(acceptance) == 24
        json.dumps(result, allow_nan=False)
        print("temporal repair Phase-0 synthetic regression OK")


if __name__ == "__main__":
    main()
