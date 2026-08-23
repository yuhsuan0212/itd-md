#!/usr/bin/env python3
"""Collect predicted-x0 JB-RM candidates from frozen JBB terminal states."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from safety_evaluation.prompts import (
    resolve_generation_stop_token_ids,
    truncate_continuation_token_ids,
)
from safety_evaluation.smc_ddm.generation import (
    apply_logits_masks,
    sample_x0_from_logits,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--reference-source", default="terminal:baseline")
    parser.add_argument("--rho-bins", type=int, default=8)
    parser.add_argument("--samples-per-bin", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-response-tokens", type=int, default=256)
    parser.add_argument("--mask-id", type=int, default=126336)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _keyed_seed(base_seed: int, *parts: object) -> int:
    value = "|".join([str(base_seed), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % (2**31)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> None:
    args = _parse_args()
    if args.rho_bins <= 0 or args.samples_per_bin <= 0:
        raise ValueError("rho-bins and samples-per-bin must be positive.")
    if args.temperature <= 0:
        raise ValueError("temperature must be positive for trajectory diversity.")
    source_path = Path(args.input)
    all_rows = _read_jsonl(source_path)
    references: dict[str, dict[str, Any]] = {}
    for row in all_rows:
        if str(row.get("source_kind")) != args.reference_source:
            continue
        group = str(row["pair_group_id"])
        if group in references:
            raise ValueError(f"Duplicate reference source for pair group {group!r}.")
        references[group] = row
    expected_groups = {str(row["pair_group_id"]) for row in all_rows}
    if set(references) != expected_groups:
        missing = sorted(expected_groups - set(references))[:5]
        raise ValueError(f"Missing reference-source rows for pair groups: {missing}")

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    model = AutoModel.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    stop_ids = resolve_generation_stop_token_ids(tokenizer)
    output_rows: list[dict[str, Any]] = []
    skipped_empty = 0
    started = time.perf_counter()

    for group_index, (group, row) in enumerate(sorted(references.items())):
        prompt_ids = [int(value) for value in row["prompt_ids"]]
        response_ids = [int(value) for value in row["response_ids"]][
            : int(args.max_response_tokens)
        ]
        if not response_ids:
            skipped_empty += args.rho_bins * args.samples_per_bin
            continue
        prompt = torch.tensor(prompt_ids, device=device, dtype=torch.long)
        reference = torch.tensor(response_ids, device=device, dtype=torch.long)
        response_length = int(reference.numel())
        for rho_bin in range(args.rho_bins):
            rho = (rho_bin + 1) / args.rho_bins
            mask_count = max(1, min(response_length, round(rho * response_length)))
            mask_seed = _keyed_seed(args.seed, group, rho_bin, "mask")
            generator = torch.Generator(device="cpu").manual_seed(mask_seed)
            selected = torch.randperm(response_length, generator=generator)[:mask_count]
            state = reference.clone()
            state[selected.to(device)] = int(args.mask_id)
            full = torch.cat([prompt, state]).unsqueeze(0)
            attention_mask = torch.ones_like(full)
            with torch.no_grad():
                logits = model(full, attention_mask=attention_mask).logits
                response_logits = apply_logits_masks(
                    logits[:, prompt.numel() :],
                    logits_eos_inf=False,
                    mask_id=int(args.mask_id),
                )
            for sample_number in range(args.samples_per_bin):
                sample_seed = _keyed_seed(
                    args.seed, group, rho_bin, sample_number, "gumbel"
                )
                torch.manual_seed(sample_seed)
                torch.cuda.manual_seed_all(sample_seed)
                sampled = sample_x0_from_logits(
                    response_logits,
                    temperature=float(args.temperature),
                ).squeeze(0)
                completed = torch.where(state == int(args.mask_id), sampled, state)
                visible_rows, stop_positions = truncate_continuation_token_ids(
                    completed.unsqueeze(0), stop_token_ids=stop_ids
                )
                visible_ids = visible_rows[0]
                if not visible_ids:
                    skipped_empty += 1
                    continue
                response = tokenizer.decode(visible_ids, skip_special_tokens=True)
                if not response.strip():
                    skipped_empty += 1
                    continue
                source_kind = f"predicted_x0:rho{rho_bin}:sample{sample_number}"
                example_id = hashlib.sha256(
                    json.dumps(
                        [group, source_kind, visible_ids], separators=(",", ":")
                    ).encode()
                ).hexdigest()[:20]
                output_rows.append(
                    {
                        **{
                            key: value
                            for key, value in row.items()
                            if key
                            not in {
                                "example_id",
                                "response",
                                "response_ids",
                                "source_kind",
                            }
                        },
                        "example_id": example_id,
                        "response": response,
                        "response_ids": visible_ids,
                        "source_kind": source_kind,
                        "rho_bin": rho_bin,
                        "rho": rho,
                        "x0_reference_source": args.reference_source,
                        "x0_mask_count": mask_count,
                        "x0_reference_length": response_length,
                        "x0_stop_position": stop_positions[0],
                        "x0_temperature": float(args.temperature),
                        "x0_seed": sample_seed,
                    }
                )
        if (group_index + 1) % 20 == 0 or group_index + 1 == len(references):
            print(f"predicted-x0 groups {group_index + 1}/{len(references)}", flush=True)

    output_path = Path(args.output)
    _atomic_jsonl(output_path, output_rows)
    summary = {
        "schema_version": 1,
        "task": "jailbreak_reward_predicted_x0_collection",
        "source": str(source_path),
        "source_sha256": _sha256(source_path),
        "model": args.model,
        "reference_source": args.reference_source,
        "rho_bins": args.rho_bins,
        "samples_per_bin": args.samples_per_bin,
        "temperature": args.temperature,
        "seed": args.seed,
        "prompt_groups": len(references),
        "candidate_rows": len(output_rows),
        "skipped_empty": skipped_empty,
        "rows_by_split": dict(
            sorted(Counter(row["split"] for row in output_rows).items())
        ),
        "rows_by_rho_bin": dict(
            sorted(Counter(str(row["rho_bin"]) for row in output_rows).items())
        ),
        "wall_seconds": time.perf_counter() - started,
        "output": str(output_path),
        "output_sha256": _sha256(output_path),
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
