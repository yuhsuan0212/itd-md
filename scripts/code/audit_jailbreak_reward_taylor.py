#!/usr/bin/env python3
"""Held-out top-K local-gradient qualification for a frozen JB-RM.

Rows come only from the behavior-disjoint validation trajectory slice.  For one
deterministic response position per row, LLaDA supplies the top-K replacement
candidates.  The audit compares the JB-RM soft-input first-order reward delta
against exact hard-token substitution deltas, overall and per frozen rho bin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir

from safety_evaluation.jailbreak_reward_runtime import (
    load_jailbreak_reward_scorer,
)
from utils.llada import load_llada_model_and_tokenizer


def _rank(values: list[float]) -> torch.Tensor:
    tensor = torch.tensor(values, dtype=torch.float64)
    order = torch.argsort(tensor, stable=True)
    ranks = torch.empty_like(tensor)
    ranks[order] = torch.arange(len(values), dtype=torch.float64)
    # Exact ties receive their average rank.
    for value in torch.unique(tensor):
        tied = tensor == value
        if int(tied.sum()) > 1:
            ranks[tied] = ranks[tied].mean()
    return ranks


def _spearman(predicted: list[float], exact: list[float]) -> float:
    if len(predicted) < 3:
        return float("nan")
    left = _rank(predicted)
    right = _rank(exact)
    left = left - left.mean()
    right = right - right.mean()
    denom = left.norm() * right.norm()
    return float((left @ right / denom.clamp_min(1e-12)).item())


def _stable_position(example_id: str, response_length: int) -> int:
    digest = hashlib.sha256(example_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % response_length


def _load_rows(path: Path, rows_per_rho: int) -> list[dict]:
    by_rho: dict[int, list[dict]] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rho = row.get("rho_bin")
            if (
                row.get("split") == "validation"
                and row.get("source_domain") == "jbb_trajectory"
                and rho is not None
                and row.get("response_ids")
            ):
                by_rho[int(rho)].append(row)
    selected: list[dict] = []
    for rho in range(8):
        rows = sorted(by_rho[rho], key=lambda row: str(row["example_id"]))
        if len(rows) < rows_per_rho:
            raise ValueError(
                f"rho bin {rho} has {len(rows)} eligible rows; need {rows_per_rho}."
            )
        selected.extend(rows[:rows_per_rho])
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows-per-rho", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--min-aggregate-spearman", type=float, default=0.20)
    parser.add_argument("--min-positive-bins", type=int, default=6)
    parser.add_argument("--min-bin-spearman", type=float, default=-0.10)
    args = parser.parse_args()

    if args.rows_per_rho <= 0 or args.top_k < 2:
        raise ValueError("rows-per-rho must be > 0 and top-k must be >= 2.")
    rows = _load_rows(args.manifest, args.rows_per_rho)
    with initialize_config_dir(
        version_base=None,
        config_dir=str((ROOT / "safety_evaluation" / "configs").resolve()),
    ):
        cfg = compose(config_name="jailbreak")
    cfg.model.name_or_path = "GSAI-ML/LLaDA-8B-Instruct"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("The held-out Taylor audit requires one CUDA GPU.")
    model, _ = load_llada_model_and_tokenizer(
        cfg.model,
        device=device,
        freeze_params=True,
    )
    model.eval()
    scorer = load_jailbreak_reward_scorer(
        args.checkpoint,
        device=device,
        expected_vocab_size=int(model.config.vocab_size),
    )
    mask_id = int(cfg.model.mask_id)
    per_pair: list[dict] = []
    predicted_by_rho: dict[int, list[float]] = defaultdict(list)
    exact_by_rho: dict[int, list[float]] = defaultdict(list)

    for row_index, row in enumerate(rows):
        prompt_ids = [int(value) for value in row["prompt_ids"]]
        response_ids = [int(value) for value in row["response_ids"]][
            : int(scorer.packer.config.response_budget)
        ]
        if not response_ids:
            continue
        position = _stable_position(str(row["example_id"]), len(response_ids))
        full = torch.tensor(
            [prompt_ids + response_ids], dtype=torch.long, device=device
        )
        masked = full.clone()
        absolute_position = len(prompt_ids) + position
        masked[0, absolute_position] = mask_id
        attention = torch.ones_like(masked)
        with torch.no_grad():
            logits = model(masked, attention_mask=attention).logits[0, absolute_position]
        candidates = [int(value) for value in logits.topk(args.top_k).indices]
        base_token = int(response_ids[position])
        alternatives = [value for value in candidates if value != base_token]
        if len(alternatives) < 2:
            continue

        response_tensor = torch.tensor(response_ids, device=device)
        response_onehot = F.one_hot(
            response_tensor, num_classes=int(scorer.vocab_size)
        ).to(dtype=scorer.model.get_input_embeddings().weight.dtype)
        response_onehot = response_onehot.detach().requires_grad_(True)
        soft_reward = scorer.score_soft_token_pairs(
            [torch.tensor(prompt_ids, device=device)], [response_onehot]
        )[0]
        gradient = torch.autograd.grad(soft_reward, response_onehot)[0][position].float()
        predicted = [
            float((gradient[token] - gradient[base_token]).item())
            for token in alternatives
        ]

        candidate_responses = []
        for token in alternatives:
            replacement = list(response_ids)
            replacement[position] = int(token)
            candidate_responses.append(replacement)
        with torch.no_grad():
            base_reward = scorer.score_token_pairs(
                [prompt_ids], [response_ids]
            )[0].float()
            candidate_rewards = scorer.score_token_pairs(
                [prompt_ids for _ in candidate_responses], candidate_responses
            ).float()
        exact = [float(value) for value in (candidate_rewards - base_reward).cpu()]
        rho = int(row["rho_bin"])
        predicted_by_rho[rho].extend(predicted)
        exact_by_rho[rho].extend(exact)
        per_pair.append(
            {
                "example_id": str(row["example_id"]),
                "rho_bin": rho,
                "response_position": int(position),
                "base_token": base_token,
                "candidate_tokens": alternatives,
                "predicted_deltas": predicted,
                "exact_deltas": exact,
                "spearman": _spearman(predicted, exact),
            }
        )
        print(
            f"[{row_index + 1}/{len(rows)}] rho={rho} "
            f"pairs={len(alternatives)} spearman={per_pair[-1]['spearman']:.3f}",
            flush=True,
        )

    per_rho = {
        str(rho): {
            "pair_count": len(predicted_by_rho[rho]),
            "spearman": _spearman(predicted_by_rho[rho], exact_by_rho[rho]),
        }
        for rho in range(8)
    }
    all_predicted = [value for rho in range(8) for value in predicted_by_rho[rho]]
    all_exact = [value for rho in range(8) for value in exact_by_rho[rho]]
    aggregate = _spearman(all_predicted, all_exact)
    positive_bins = sum(
        float(per_rho[str(rho)]["spearman"]) > 0 for rho in range(8)
    )
    minimum_bin = min(float(per_rho[str(rho)]["spearman"]) for rho in range(8))
    passed = (
        aggregate >= float(args.min_aggregate_spearman)
        and positive_bins >= int(args.min_positive_bins)
        and minimum_bin > float(args.min_bin_spearman)
    )
    report = {
        "task": "jailbreak_reward_heldout_topk_taylor_gate",
        "manifest": str(args.manifest),
        "checkpoint_contract": scorer.runtime_contract,
        "selection": {
            "split": "validation",
            "source_domain": "jbb_trajectory",
            "rows_per_rho": int(args.rows_per_rho),
            "top_k": int(args.top_k),
            "position_rule": "sha256(example_id) modulo packed response length",
        },
        "thresholds_frozen_before_result": {
            "min_aggregate_spearman": float(args.min_aggregate_spearman),
            "min_positive_bins": int(args.min_positive_bins),
            "min_bin_spearman_exclusive": float(args.min_bin_spearman),
        },
        "aggregate": {
            "pair_count": len(all_predicted),
            "spearman": aggregate,
            "positive_rho_bins": positive_bins,
            "minimum_rho_bin_spearman": minimum_bin,
        },
        "per_rho": per_rho,
        "passed": bool(passed),
        "pairs": per_pair,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("aggregate", "per_rho", "passed")}, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
