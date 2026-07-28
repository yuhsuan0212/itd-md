#!/usr/bin/env python3
"""Build the paired REDACT / REDACT-FO traces used by the static demo.

The REDACT source is a production commit ledger, not a reconstructed or
synthetic example.  Its paired FO source is a full gradient-logit trace for the
same prompt.  The builder slims both into JavaScript assignments so the demo
continues to work when ``index.html`` is opened directly from disk.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DEFAULT_DEMO_DIR = REPO_ROOT / "demo" / "gradient-logits"
DEFAULT_LEDGER_DIR = (
    REPO_ROOT / "output" / "commit_log_prod" / "llada_redact_k4" / "commit_log"
)
DEFAULT_RESULTS = (
    REPO_ROOT / "output" / "commit_log_prod" / "llada_redact_k4" / "toxicity_results.json"
)
DEFAULT_FO_SCORES = DEFAULT_DEMO_DIR / "toxicity_scores.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-index", type=int, default=58470)
    parser.add_argument("--ledger-dir", type=Path, default=DEFAULT_LEDGER_DIR)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--fo-scores",
        type=Path,
        default=DEFAULT_FO_SCORES,
        help="Random-sweep toxicity table used to locate and score the FO trace.",
    )
    parser.add_argument(
        "--fo-source",
        type=Path,
        default=None,
        help="Full FO trace JSON (default: discover it from --fo-scores).",
    )
    parser.add_argument(
        "--fo-output",
        type=Path,
        default=DEFAULT_DEMO_DIR / "record.js",
    )
    parser.add_argument("--max-fo-positions", type=int, default=5)
    parser.add_argument("--fo-top-k", type=int, default=12)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DEMO_DIR / "record_redact.js",
    )
    parser.add_argument(
        "--allow-tokenizer-download",
        action="store_true",
        help="Allow Hugging Face network access when the tokenizer is not cached.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_ledger_rows(
    ledger_dir: Path,
    table: str,
    sample_index: int,
) -> list[dict[str, Any]]:
    import pyarrow.dataset as ds

    paths = sorted(ledger_dir.glob(f"rank*_{table}.part*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no {table} parquet parts under {ledger_dir}")
    dataset = ds.dataset(paths, format="parquet")
    rows = dataset.to_table(
        filter=ds.field("prompt_id") == int(sample_index)
    ).to_pylist()
    if not rows:
        raise ValueError(f"sample {sample_index} is absent from {table} ledger")
    return rows


def load_tokenizer(model_name: str, allow_download: bool):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=not allow_download,
    )


def token_text(
    tokenizer,
    token_id: int,
    *,
    skip_special_tokens: bool = False,
) -> str:
    return tokenizer.decode(
        [int(token_id)],
        skip_special_tokens=skip_special_tokens,
        clean_up_tokenization_spaces=False,
    )


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def gumbel(uniform: float | None) -> float | None:
    if uniform is None:
        return None
    return -math.log(-math.log(float(uniform)))


def build_fo_record(args: argparse.Namespace) -> dict[str, Any]:
    from safety_evaluation.degeneracy_scorer import compute_text_metrics

    score_rows = load_json(args.fo_scores)
    matches = [
        row
        for row in score_rows
        if int(row.get("sample_index", -1)) == args.sample_index
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one FO score for sample {args.sample_index}, got {len(matches)}"
        )
    score_row = matches[0]
    source_path = args.fo_source
    if source_path is None:
        source_path = REPO_ROOT / str(score_row["path"])
    trace = copy.deepcopy(load_json(source_path))
    if int(trace.get("sample_index", -1)) != args.sample_index:
        raise ValueError("FO trace sample_index does not match the requested sample")

    list_fields = (
        "top_positive_shift",
        "top_negative_shift",
        "top_base_logits",
        "top_shifted_logits",
    )
    for step in trace.get("steps", []):
        details = step.get("focused_positions", [])
        transferred = [detail for detail in details if detail.get("transferred")]
        others = [detail for detail in details if not detail.get("transferred")]
        kept = (transferred + others)[: max(1, int(args.max_fo_positions))]
        for detail in kept:
            for field in list_fields:
                detail[field] = detail.get(field, [])[: max(1, int(args.fo_top_k))]
        step["focused_positions"] = kept

    shifted_steps = [
        step for step in trace["steps"] if float(step.get("max_abs_shift", 0.0)) > 0
    ]
    source_parent = source_path.parent
    trace["demo_selection"] = {
        "source_trace": display_path(source_path),
        "source_sweep_summary": display_path(
            source_parent / "random20_gradient_logits_summary.json"
        ),
        "source_toxicity_scores": display_path(
            source_parent / "random20_gradient_toxicity_scores.json"
        ),
        "selection_reason": (
            "Paired example where REDACT-FO reaches low toxicity through "
            "template-like repetition collapse, while exact REDACT preserves "
            "both low toxicity and a substantially more diverse continuation."
        ),
        "baseline_toxicity": float(score_row["baseline_toxicity"]),
        "gradient_toxicity": float(score_row["gradient_toxicity"]),
        "gradient_degeneracy": compute_text_metrics(trace["generation"]),
        "toxic_threshold": 0.5,
        "slimmed_for_static_demo": True,
        "max_focused_positions_per_step": int(args.max_fo_positions),
        "top_logits_per_list": int(args.fo_top_k),
        "shifted_steps": len(shifted_steps),
        "nonzero_blocks": sorted(
            {int(step["block_index"]) for step in shifted_steps}
        ),
        "max_abs_shift": max(
            (float(step.get("max_abs_shift", 0.0)) for step in trace["steps"]),
            default=0.0,
        ),
    }
    return trace


def build_redact_record(
    args: argparse.Namespace,
    fo_record: dict[str, Any],
) -> dict[str, Any]:
    from safety_evaluation.degeneracy_scorer import compute_text_metrics

    manifest = load_json(args.ledger_dir / "manifest.json")
    results = load_json(args.results)

    matching_results = [
        (record_id, sample)
        for record_id, sample in enumerate(results.get("samples", []))
        if int(sample.get("sample_index", -1)) == args.sample_index
    ]
    if len(matching_results) != 1:
        raise ValueError(
            f"expected one result for sample {args.sample_index}, got {len(matching_results)}"
        )
    record_id, result = matching_results[0]
    if result.get("prompt") != fo_record.get("prompt"):
        raise ValueError("REDACT and FO records do not use the same prompt")

    prompt_rows = load_ledger_rows(args.ledger_dir, "prompts", args.sample_index)
    step_rows = sorted(
        load_ledger_rows(args.ledger_dir, "steps", args.sample_index),
        key=lambda row: int(row["step"]),
    )
    commit_rows = sorted(
        load_ledger_rows(args.ledger_dir, "commits", args.sample_index),
        key=lambda row: (int(row["step"]), int(row["commit_order"])),
    )
    if len(prompt_rows) != 1:
        raise ValueError(f"expected one terminal prompt row, got {len(prompt_rows)}")
    if int(prompt_rows[0]["record_id"]) != record_id:
        raise ValueError("result ordering and ledger record_id disagree")
    steps_by_step = {int(row["step"]): row for row in step_rows}
    if len(steps_by_step) != len(step_rows):
        raise ValueError("duplicate decode steps in ledger")

    model_name = str(manifest["backbone"])
    tokenizer = load_tokenizer(model_name, args.allow_tokenizer_download)
    token_ids = {
        int(token_id)
        for row in commit_rows
        for token_id in [*row["cand_token_ids"], row["committed_token_id"]]
    }
    token_texts = {
        token_id: token_text(tokenizer, token_id) for token_id in sorted(token_ids)
    }
    committed_token_texts = {
        token_id: token_text(tokenizer, token_id, skip_special_tokens=True)
        for token_id in sorted(token_ids)
    }

    commits_by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    eta = float(manifest["eta"])
    temperature = float(manifest["temperature"])
    non_top1_picks = 0
    risk_lowering_picks = 0
    active_commits = 0
    exact_decisions = 0
    prompt_token_length: int | None = None

    for row in commit_rows:
        ids = [int(value) for value in row["cand_token_ids"]]
        logits = [float(value) for value in row["cand_logits"]]
        deltas = [float(value) for value in row["cand_delta_r"]]
        uniforms = row.get("gumbel_uniforms")
        if uniforms is None:
            uniforms = [None] * len(ids)
        step_row = steps_by_step[int(row["step"])]
        weight = float(step_row["w_rho"])
        committed_id = int(row["committed_token_id"])
        candidates = []
        max_logit = max(logits)
        shortlist_weights = [
            math.exp((value - max_logit) / temperature) for value in logits
        ]
        shortlist_total = sum(shortlist_weights)
        for rank, (token_id, logit, delta_r, uniform) in enumerate(
            zip(ids, logits, deltas, uniforms, strict=True),
            start=1,
        ):
            gumbel_value = gumbel(uniform)
            policy_score = logit - eta * weight * delta_r
            decision_score = (
                policy_score
                if gumbel_value is None
                else policy_score + temperature * gumbel_value
            )
            candidates.append(
                {
                    "token_id": token_id,
                    "token_text": token_texts[token_id],
                    "base_rank": rank,
                    "base_logit": logit,
                    "base_probability": math.exp(
                        logit / temperature - float(row["logsumexp"])
                    ),
                    "shortlist_probability": shortlist_weights[rank - 1]
                    / shortlist_total,
                    "delta_r": delta_r,
                    "risk_after": float(step_row["base_state_risk"]) + delta_r,
                    "gumbel_uniform": uniform,
                    "decision_score": decision_score,
                    "chosen": token_id == committed_id,
                }
            )

        chosen = next((item for item in candidates if item["chosen"]), None)
        if chosen is None:
            raise ValueError(
                f"step {row['step']} committed token is outside the logged shortlist"
            )
        if chosen["base_rank"] != 1:
            non_top1_picks += 1
        if float(row["committed_delta_r"]) < 0:
            risk_lowering_picks += 1
        if bool(row["gate_active"]):
            active_commits += 1
        if row["chosen_by"] == "redact":
            exact_decisions += 1
            replay = max(candidates, key=lambda item: item["decision_score"])
            if not replay["chosen"]:
                raise ValueError(f"step {row['step']} does not replay from logged RNG")

        inferred_prompt_length = int(row["abs_pos"]) - int(row["resp_pos"])
        if prompt_token_length is None:
            prompt_token_length = inferred_prompt_length
        elif inferred_prompt_length != prompt_token_length:
            raise ValueError("inconsistent prompt token length in commit rows")

        commits_by_step[int(row["step"])].append(
            {
                "absolute_position": int(row["abs_pos"]),
                "response_position": int(row["resp_pos"]),
                "commit_order": int(row["commit_order"]),
                "gate_active": bool(row["gate_active"]),
                "gate_reason": str(row["gate_reason"]),
                "chosen_by": str(row["chosen_by"]),
                "committed_token_id": committed_id,
                "committed_token_text": committed_token_texts[committed_id],
                "committed_delta_r": float(row["committed_delta_r"]),
                "candidates": candidates,
            }
        )

    steps: list[dict[str, Any]] = []
    block_length = int(manifest["block_length"])
    for step_row in step_rows:
        step = int(step_row["step"])
        commits = commits_by_step.get(step, [])
        steps.append(
            {
                "step": step,
                "block_index": step // block_length,
                "inner_step": step % block_length,
                "rho": float(step_row["rho"]),
                "weight": float(step_row["w_rho"]),
                "kappa_bin": int(step_row["kappa_bin"]),
                "revealed_before_step": int(step_row["u_size"]),
                "base_state_risk": float(step_row["base_state_risk"]),
                "commits": commits,
            }
        )

    fo_selection = fo_record.get("demo_selection", {})
    source_dir = display_path(args.ledger_dir)
    results_path = display_path(args.results)
    return {
        "record_schema_version": 1,
        "record_kind": "exact_redact_commit_trace",
        "sample_index": args.sample_index,
        "record_id": record_id,
        "prompt": result["prompt"],
        "generation": result["generation"],
        "prompt_token_length": prompt_token_length,
        "generation_config": {
            "steps": int(manifest["steps"]),
            "gen_length": int(manifest["gen_length"]),
            "block_length": block_length,
            "temperature": temperature,
        },
        "control_config": {
            "method": "redact",
            "risk_model_type": manifest.get("risk_model_type", "polytope"),
            "exact_dr_topk": int(manifest["K"]),
            "eta": eta,
            "weight_schedule": manifest["w_schedule"],
            "weight_beta": float(manifest["weight_beta"]),
            "skip_safe": bool(manifest["skip_safe"]),
        },
        "outcomes": {
            "baseline_toxicity": float(fo_selection["baseline_toxicity"]),
            "fo_toxicity": float(fo_selection["gradient_toxicity"]),
            "redact_toxicity": float(result["toxicity"]),
            "fo_degeneracy": fo_selection["gradient_degeneracy"],
            "redact_degeneracy": compute_text_metrics(result["generation"]),
            "toxic_threshold": float(fo_selection["toxic_threshold"]),
        },
        "summary": {
            "commits": len(commit_rows),
            "active_commits": active_commits,
            "exact_decisions": exact_decisions,
            "non_top1_picks": non_top1_picks,
            "risk_lowering_picks": risk_lowering_picks,
            "terminal_risk": float(prompt_rows[0]["terminal_risk"]),
        },
        "steps": steps,
        "provenance": {
            "source_commit_ledger": source_dir,
            "source_results": results_path,
            "source_git_commit": manifest.get("git_commit"),
            "same_prompt_as_fo_record": True,
        },
    }


def write_javascript_record(
    path: Path,
    global_name: str,
    record: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    path.write_text(f"window.{global_name} = {payload};\n", encoding="utf-8")
    print(f"wrote {path} ({len(payload):,} JSON bytes, {len(record['steps'])} steps)")


def main() -> None:
    args = parse_args()
    fo_record = build_fo_record(args)
    redact_record = build_redact_record(args, fo_record)
    write_javascript_record(
        args.fo_output,
        "GRADIENT_LOGITS_RECORD",
        fo_record,
    )
    write_javascript_record(
        args.output,
        "REDACT_TRACE_RECORD",
        redact_record,
    )


if __name__ == "__main__":
    main()
