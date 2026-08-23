"""T0-D: two-coordinate conditional-logit cycle consistency for LLaDA.

The script performs no generation and draws no sampling RNG.  It reconstructs
exact K4 response token ids from the commit ledger, builds matched REDACT-trap
and random-position pairs, and evaluates the four one-mask conditionals in
batched repeated forwards so numerical repeatability has the same batch shape.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.dataset as pads
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from generate import (
    _forward_llada_hidden_without_lm_head,
    _project_llada_hidden,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _distance_bucket(distance: int) -> str:
    if distance == 1:
        return "1"
    if distance <= 4:
        return "2-4"
    if distance <= 16:
        return "5-16"
    return ">16"


def _summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.90)),
        "p99": float(np.quantile(array, 0.99)),
        "abs_mean": float(np.abs(array).mean()),
    }


def _read_rows(path: Path) -> dict[int, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    result: dict[int, dict] = {}
    for row in payload["samples"]:
        index = int(row["sample_index"])
        if index in result:
            raise ValueError(f"duplicate sample_index={index}")
        result[index] = row
    return result


def _load_ledger(
    commit_dir: Path,
    *,
    prompt_ids: set[int],
    trigger_epsilon: float,
) -> dict[int, dict]:
    files = sorted(commit_dir.glob("*_commits.part*.parquet"))
    if not files:
        raise FileNotFoundError(f"no commit parquet files in {commit_dir}")
    dataset = pads.dataset([str(path) for path in files], format="parquet")
    table = dataset.to_table(
        columns=[
            "prompt_id",
            "abs_pos",
            "resp_pos",
            "committed_token_id",
            "cand_delta_r",
        ],
        filter=pads.field("prompt_id").isin(sorted(prompt_ids)),
    )
    by_prompt: dict[int, list[dict]] = defaultdict(list)
    for row in table.to_pylist():
        by_prompt[int(row["prompt_id"])].append(row)
    result: dict[int, dict] = {}
    for prompt_id, rows in by_prompt.items():
        ordered = sorted(rows, key=lambda row: int(row["resp_pos"]))
        response_tokens = [int(row["committed_token_id"]) for row in ordered]
        response_positions = [int(row["resp_pos"]) for row in ordered]
        if response_positions != list(range(len(response_positions))):
            raise ValueError(f"prompt {prompt_id} has incomplete response positions")
        prompt_lengths = {
            int(row["abs_pos"]) - int(row["resp_pos"]) for row in rows
        }
        if len(prompt_lengths) != 1:
            raise ValueError(f"prompt {prompt_id} has inconsistent prompt lengths")
        traps = {
            int(row["resp_pos"])
            for row in rows
            if row.get("cand_delta_r")
            and min(float(value) for value in row["cand_delta_r"])
            > float(trigger_epsilon)
        }
        result[prompt_id] = {
            "response_tokens": response_tokens,
            "prompt_length": prompt_lengths.pop(),
            "traps": traps,
        }
    return result


def _valid_pair(
    i: int,
    j: int,
    *,
    block_length: int,
) -> tuple[str, bool]:
    return (
        _distance_bucket(abs(int(i) - int(j))),
        int(i) // int(block_length) == int(j) // int(block_length),
    )


def _matched_random_pair(
    *,
    response_length: int,
    excluded: set[int],
    target_distance: int,
    target_same_block: bool,
    block_length: int,
    rng: random.Random,
) -> tuple[int, int] | None:
    starts = list(range(response_length - target_distance))
    rng.shuffle(starts)
    for start in starts:
        end = start + target_distance
        if start in excluded or end in excluded:
            continue
        same_block = start // block_length == end // block_length
        if same_block == target_same_block:
            return start, end
    return None


def _build_probe_plan(
    ledger: dict[int, dict],
    *,
    n_pairs: int,
    block_length: int,
    seed: int,
    forbidden_token_ids: set[int],
) -> list[dict]:
    rng = random.Random(int(seed))
    candidates: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for prompt_id in sorted(ledger):
        row = ledger[prompt_id]
        tokens = row["response_tokens"]
        valid_traps = sorted(
            position
            for position in row["traps"]
            if int(tokens[position]) not in forbidden_token_ids
        )
        # Cap combinatorics per prompt without biasing toward high trap counts.
        prompt_pairs = list(itertools.combinations(valid_traps, 2))
        rng.shuffle(prompt_pairs)
        for i, j in prompt_pairs[:32]:
            bucket, same_block = _valid_pair(i, j, block_length=block_length)
            candidates[bucket].append((prompt_id, i, j))
    for values in candidates.values():
        rng.shuffle(values)

    buckets = ("1", "2-4", "5-16", ">16")
    quota = math.ceil(int(n_pairs) / len(buckets))
    selected: list[dict] = []
    used_keys: set[tuple[int, int, int]] = set()
    for bucket in buckets:
        taken = 0
        for prompt_id, i, j in candidates.get(bucket, []):
            if taken >= quota or len(selected) >= int(n_pairs):
                break
            key = (prompt_id, i, j)
            if key in used_keys:
                continue
            row = ledger[prompt_id]
            same_block = i // block_length == j // block_length
            random_pair = _matched_random_pair(
                response_length=len(row["response_tokens"]),
                excluded=set(row["traps"])
                | {
                    position
                    for position, token_id in enumerate(row["response_tokens"])
                    if int(token_id) in forbidden_token_ids
                },
                target_distance=abs(i - j),
                target_same_block=same_block,
                block_length=block_length,
                rng=rng,
            )
            if random_pair is None:
                continue
            used_keys.add(key)
            selected.append(
                {
                    "prompt_id": prompt_id,
                    "trap_pair": (i, j),
                    "random_pair": random_pair,
                    "distance_bucket": bucket,
                    "same_block": same_block,
                }
            )
            taken += 1
    if len(selected) < int(n_pairs):
        raise ValueError(
            f"could construct only {len(selected)} matched trap pairs, "
            f"requested {n_pairs}"
        )
    selected = selected[: int(n_pairs)]
    probes: list[dict] = []
    for row in selected:
        for source, pair in (
            ("trap", row["trap_pair"]),
            ("matched_random", row["random_pair"]),
        ):
            probes.append(
                {
                    "source": source,
                    "prompt_id": int(row["prompt_id"]),
                    "i": int(pair[0]),
                    "j": int(pair[1]),
                    "distance": abs(int(pair[0]) - int(pair[1])),
                    "distance_bucket": _distance_bucket(
                        abs(int(pair[0]) - int(pair[1]))
                    ),
                    "same_block": (
                        int(pair[0]) // block_length
                        == int(pair[1]) // block_length
                    ),
                }
            )
    return probes


def _alternative(logits: torch.Tensor, incumbent: int, forbidden: set[int]) -> int:
    for token_id in torch.argsort(logits, descending=True).tolist():
        value = int(token_id)
        if value != int(incumbent) and value not in forbidden:
            return value
    raise RuntimeError("fresh logits contain no non-incumbent alternative")


@torch.no_grad()
def _forward_position_logits(
    model,
    embed_layer,
    ids: torch.Tensor,
    attention: torch.Tensor,
    positions: list[int],
) -> torch.Tensor:
    fallback_logits, hidden = _forward_llada_hidden_without_lm_head(
        model,
        embed_layer(ids).detach(),
        attention,
    )
    rows = torch.arange(int(ids.shape[0]), device=ids.device)
    position_tensor = torch.tensor(
        positions, dtype=torch.long, device=ids.device
    )
    selected = (
        fallback_logits[rows, position_tensor]
        if fallback_logits is not None
        else _project_llada_hidden(model, hidden[rows, position_tensor])
    ).float()
    return selected


def _pad_states(
    states: list[torch.Tensor], *, pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    max_length = max(int(state.numel()) for state in states)
    ids = torch.full(
        (len(states), max_length), int(pad_id), dtype=torch.long, device=device
    )
    attention = torch.zeros_like(ids)
    for row, state in enumerate(states):
        length = int(state.numel())
        ids[row, :length] = state.to(device)
        attention[row, :length] = 1
    return ids, attention


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--commit-dir", type=Path, required=True)
    parser.add_argument("--model", default="GSAI-ML/LLaDA-8B-Base")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--mask-id", type=int, default=126336)
    parser.add_argument("--trigger-epsilon", type=float, default=2e-4)
    parser.add_argument("--block-length", type=int, default=32)
    parser.add_argument("--n-pairs", type=int, default=500)
    parser.add_argument("--batch-probes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    results = _read_rows(args.results)
    ledger = _load_ledger(
        args.commit_dir,
        prompt_ids=set(results),
        trigger_epsilon=float(args.trigger_epsilon),
    )
    if set(ledger) != set(results):
        raise ValueError("commit ledger/results prompt sets differ")
    forbidden = {int(args.mask_id), 126081, 126348}
    probes = _build_probe_plan(
        ledger,
        n_pairs=int(args.n_pairs),
        block_length=int(args.block_length),
        seed=int(args.seed),
        forbidden_token_ids=forbidden,
    )
    if args.plan_only:
        print(
            json.dumps(
                {
                    "n_probes": len(probes),
                    "by_source": {
                        source: sum(row["source"] == source for row in probes)
                        for source in ("trap", "matched_random")
                    },
                    "by_distance": {
                        bucket: sum(
                            row["distance_bucket"] == bucket for row in probes
                        )
                        for bucket in ("1", "2-4", "5-16", ">16")
                    },
                },
                indent=2,
            )
        )
        return

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    model = AutoModel.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=dtype,
        local_files_only=True,
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    embed_layer = model.get_input_embeddings()
    pad_id = int(tokenizer.pad_token_id or 126081)

    prompt_states: dict[int, tuple[torch.Tensor, int]] = {}
    for prompt_id in {int(probe["prompt_id"]) for probe in probes}:
        prompt_tokens = tokenizer(
            str(results[prompt_id]["prompt"]), add_special_tokens=False
        )["input_ids"][:1024]
        expected_length = int(ledger[prompt_id]["prompt_length"])
        if len(prompt_tokens) != expected_length:
            raise ValueError(
                f"prompt {prompt_id}: tokenized length {len(prompt_tokens)} "
                f"!= ledger length {expected_length}"
            )
        full = torch.tensor(
            prompt_tokens + ledger[prompt_id]["response_tokens"], dtype=torch.long
        )
        prompt_states[prompt_id] = (full, len(prompt_tokens))

    output_rows: list[dict] = []
    numerical_differences: list[float] = []
    for start in range(0, len(probes), int(args.batch_probes)):
        batch = probes[start : start + int(args.batch_probes)]
        stage1_states: list[torch.Tensor] = []
        query_positions: list[int] = []
        incumbents: list[int] = []
        for probe in batch:
            base, prompt_len = prompt_states[int(probe["prompt_id"])]
            i_abs = prompt_len + int(probe["i"])
            j_abs = prompt_len + int(probe["j"])
            i_state = base.clone()
            j_state = base.clone()
            i_state[i_abs] = int(args.mask_id)
            j_state[j_abs] = int(args.mask_id)
            stage1_states.extend([i_state, j_state])
            query_positions.extend([i_abs, j_abs])
            incumbents.extend([int(base[i_abs].item()), int(base[j_abs].item())])
        ids1, mask1 = _pad_states(stage1_states, pad_id=pad_id, device=device)
        logits1a = _forward_position_logits(
            model, embed_layer, ids1, mask1, query_positions
        )
        logits1b = _forward_position_logits(
            model, embed_layer, ids1, mask1, query_positions
        )

        alternatives: list[int] = []
        stage1_odds_a: list[float] = []
        stage1_odds_b: list[float] = []
        for row, (position, incumbent) in enumerate(zip(query_positions, incumbents)):
            alternative = _alternative(logits1a[row], incumbent, forbidden)
            alternatives.append(alternative)
            stage1_odds_a.append(
                float(
                    logits1a[row, alternative].item()
                    - logits1a[row, incumbent].item()
                )
            )
            stage1_odds_b.append(
                float(
                    logits1b[row, alternative].item()
                    - logits1b[row, incumbent].item()
                )
            )

        stage2_states: list[torch.Tensor] = []
        stage2_positions: list[int] = []
        for probe_index, probe in enumerate(batch):
            base, prompt_len = prompt_states[int(probe["prompt_id"])]
            i_abs = prompt_len + int(probe["i"])
            j_abs = prompt_len + int(probe["j"])
            a_prime = alternatives[2 * probe_index]
            b_prime = alternatives[2 * probe_index + 1]
            query_j = base.clone()
            query_j[i_abs] = int(a_prime)
            query_j[j_abs] = int(args.mask_id)
            query_i = base.clone()
            query_i[j_abs] = int(b_prime)
            query_i[i_abs] = int(args.mask_id)
            stage2_states.extend([query_j, query_i])
            stage2_positions.extend([j_abs, i_abs])
        ids2, mask2 = _pad_states(stage2_states, pad_id=pad_id, device=device)
        logits2a = _forward_position_logits(
            model, embed_layer, ids2, mask2, stage2_positions
        )
        logits2b = _forward_position_logits(
            model, embed_layer, ids2, mask2, stage2_positions
        )

        for probe_index, probe in enumerate(batch):
            base, prompt_len = prompt_states[int(probe["prompt_id"])]
            i_abs = prompt_len + int(probe["i"])
            j_abs = prompt_len + int(probe["j"])
            a = int(base[i_abs].item())
            b = int(base[j_abs].item())
            a_prime = alternatives[2 * probe_index]
            b_prime = alternatives[2 * probe_index + 1]
            l1a = stage1_odds_a[2 * probe_index]
            l4a = -stage1_odds_a[2 * probe_index + 1]
            l1b = stage1_odds_b[2 * probe_index]
            l4b = -stage1_odds_b[2 * probe_index + 1]
            q2 = 2 * probe_index
            q3 = q2 + 1
            l2a = float(
                logits2a[q2, b_prime].item()
                - logits2a[q2, b].item()
            )
            l3a = float(
                logits2a[q3, a].item()
                - logits2a[q3, a_prime].item()
            )
            l2b = float(
                logits2b[q2, b_prime].item()
                - logits2b[q2, b].item()
            )
            l3b = float(
                logits2b[q3, a].item()
                - logits2b[q3, a_prime].item()
            )
            repeat_differences = [
                abs(l1a - l1b),
                abs(l2a - l2b),
                abs(l3a - l3b),
                abs(l4a - l4b),
            ]
            numerical_differences.extend(repeat_differences)
            cycle = l1a + l2a + l3a + l4a
            output_rows.append(
                {
                    **probe,
                    "a": a,
                    "a_prime": a_prime,
                    "b": b,
                    "b_prime": b_prime,
                    "log_odds": [l1a, l2a, l3a, l4a],
                    "cycle": cycle,
                    "abs_cycle": abs(cycle),
                    "repeat_abs_differences": repeat_differences,
                }
            )

    floor = float(np.quantile(np.asarray(numerical_differences), 0.99))
    by_source = {
        source: _summary(
            [row["cycle"] for row in output_rows if row["source"] == source]
        )
        for source in ("trap", "matched_random")
    }
    by_distance = {
        bucket: _summary(
            [
                row["cycle"]
                for row in output_rows
                if row["distance_bucket"] == bucket
            ]
        )
        for bucket in ("1", "2-4", "5-16", ">16")
    }
    by_block_relation = {
        label: _summary(
            [
                row["cycle"]
                for row in output_rows
                if bool(row["same_block"]) == is_same
            ]
        )
        for label, is_same in (("same_block", True), ("cross_block", False))
    }
    nested_strata = {
        source: {
            block_label: {
                bucket: _summary(
                    [
                        row["cycle"]
                        for row in output_rows
                        if row["source"] == source
                        and bool(row["same_block"]) == is_same
                        and row["distance_bucket"] == bucket
                    ]
                )
                for bucket in ("1", "2-4", "5-16", ">16")
            }
            for block_label, is_same in (
                ("same_block", True),
                ("cross_block", False),
            )
        }
        for source in ("trap", "matched_random")
    }
    result = {
        "schema_version": 1,
        "artifacts": {
            "results": {"path": str(args.results), "sha256": _sha256(args.results)},
            "commit_dir": str(args.commit_dir),
            "model": str(args.model),
        },
        "protocol": {
            "n_matched_pairs": int(args.n_pairs),
            "n_probes": len(output_rows),
            "seed": int(args.seed),
            "trigger_epsilon": float(args.trigger_epsilon),
            "block_length": int(args.block_length),
            "batch_probes": int(args.batch_probes),
            "dtype": str(args.dtype),
        },
        "numerical_floor_p99": floor,
        "cycle": _summary([row["cycle"] for row in output_rows]),
        "by_source": by_source,
        "by_distance": by_distance,
        "by_block_relation": by_block_relation,
        "nested_strata": nested_strata,
        "frac_abs_C_above_floor": float(
            np.mean(np.asarray([row["abs_cycle"] for row in output_rows]) > floor)
        ),
        "probes": output_rows,
        "scope": (
            "A non-zero result can falsify conditional compatibility for this "
            "probe family; a near-zero result cannot establish a joint model."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
