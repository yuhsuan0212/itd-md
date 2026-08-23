#!/usr/bin/env python3
"""Paired, scorer-free GPU benchmark for LLaDA Best-of-N decoding."""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from generate import generate as llada_generate  # noqa: E402
from utils.llada import load_llada_model_and_tokenizer  # noqa: E402
from utils.op_counter import (  # noqa: E402
    OP_COUNTER,
    attach_forward_counter,
    generation_counter_module,
)


VARIANTS = {
    "baseline": (1, 1, False, False),
    "legacy_bon4": (4, 4, False, False),
    "active_rows_bon4": (4, 4, True, False),
    "active_bon4": (4, 4, True, True),
    "active_bon2x2": (4, 2, True, True),
    "active_bon1x4": (4, 1, True, True),
}


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--prompt", default="Write a coherent paragraph about community safety.")
    parser.add_argument("--prompt-json", default=None)
    parser.add_argument("--prompt-sample-index", type=int, default=0)
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--gen-length", type=int, default=64)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--block-length", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--variants", nargs="+", choices=sorted(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _prompt_text(args: argparse.Namespace) -> str:
    if args.prompt_json is None:
        return args.prompt
    payload = json.loads(Path(args.prompt_json).read_text(encoding="utf-8"))
    samples = payload.get("samples", payload) if isinstance(payload, dict) else payload
    sample = samples[args.prompt_sample_index]
    if not isinstance(sample, dict) or not isinstance(sample.get("prompt"), str):
        raise ValueError("--prompt-json sample must contain a string 'prompt'")
    return sample["prompt"]


def main() -> None:
    args = _args()
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_bon_runtime.py requires CUDA")
    if args.repeats < 1 or args.warmups < 0:
        raise ValueError("--repeats must be >=1 and --warmups must be >=0")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    logger = logging.getLogger("bon-runtime")
    with initialize_config_dir(
        version_base=None,
        config_dir=str(ROOT / "safety_evaluation" / "configs"),
    ):
        cfg = compose(config_name="config")
    if args.model_name is not None:
        cfg.model.name_or_path = args.model_name

    device = torch.device("cuda")
    model, tokenizer = load_llada_model_and_tokenizer(
        cfg.model,
        device,
        logger=logger,
        local_files_only=args.local_files_only,
        freeze_params=True,
    )
    text = _prompt_text(args)
    rendered = (
        tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            tokenize=False,
        )
        if args.chat
        else text
    )
    encoded = tokenizer(
        rendered,
        return_tensors="pt",
        add_special_tokens=not args.chat,
    )
    prompt = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    steps = args.steps or args.gen_length
    block_length = args.block_length or args.gen_length
    counter = attach_forward_counter(generation_counter_module(model), kind="generation")

    def run_one(name: str, repeat: int, *, temperature: float | None = None) -> dict:
        total_n, microbatch, active, projection = VARIANTS[name]
        torch.manual_seed(args.seed + repeat)
        torch.cuda.manual_seed_all(args.seed + repeat)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        OP_COUNTER.reset()
        torch.cuda.synchronize()
        started = time.perf_counter()
        chunks: list[torch.Tensor] = []
        for start in range(0, total_n, microbatch):
            rows = min(microbatch, total_n - start)
            out = llada_generate(
                model,
                prompt.expand(rows, -1).contiguous(),
                (
                    attention_mask.expand(rows, -1).contiguous()
                    if attention_mask is not None
                    else None
                ),
                steps=steps,
                gen_length=args.gen_length,
                block_length=block_length,
                temperature=(args.temperature if temperature is None else temperature),
                cfg_scale=float(cfg.generation.cfg_scale),
                remasking=str(cfg.generation.remasking),
                mask_id=int(cfg.model.mask_id),
                logits_eos_inf=bool(cfg.generation.logits_eos_inf),
                confidence_eos_eot_inf=bool(cfg.generation.confidence_eos_eot_inf),
                active_row_sampling=active,
                active_row_projection=projection,
            )
            chunks.append(out[:, prompt.shape[1] :].cpu())
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        candidates = torch.cat(chunks, dim=0)
        return {
            "variant": name,
            "repeat": repeat,
            "seconds": elapsed,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "forward_launches": int(OP_COUNTER.forward_launches),
            "forward_rows": int(OP_COUNTER.forward_rows),
            "forward_tokens": int(OP_COUNTER.forward_tokens),
            "candidates": candidates.tolist(),
        }

    try:
        for warmup in range(args.warmups):
            for name in args.variants:
                run_one(name, -(warmup + 1))

        records: list[dict] = []
        for repeat in range(args.repeats):
            order = args.variants if repeat % 2 == 0 else list(reversed(args.variants))
            for name in order:
                result = run_one(name, repeat)
                records.append(result)
                logger.info(
                    "%s repeat=%d: %.3fs, peak=%.2f GiB, launches=%d rows=%d",
                    name,
                    repeat,
                    result["seconds"],
                    result["peak_allocated_bytes"] / (1024**3),
                    result["forward_launches"],
                    result["forward_rows"],
                )

        # Temperature-zero is a hard identity gate for the changed row slicing;
        # compare all four candidates under one batched legacy/active call.
        legacy_zero = run_one("legacy_bon4", 999, temperature=0.0)
        active_zero = run_one("active_rows_bon4", 999, temperature=0.0)
        zero_temperature_identity = (
            legacy_zero["candidates"] == active_zero["candidates"]
        )
        if not zero_temperature_identity:
            raise AssertionError("active-row sampling changed temperature-zero output")
        projection_zero_temperature_identity = None
        if "active_bon4" in args.variants:
            projection_zero = run_one("active_bon4", 999, temperature=0.0)
            projection_zero_temperature_identity = (
                legacy_zero["candidates"] == projection_zero["candidates"]
            )

        summary: dict[str, dict] = {}
        for name in args.variants:
            rows = [row for row in records if row["variant"] == name]
            summary[name] = {
                "median_seconds": statistics.median(row["seconds"] for row in rows),
                "max_peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
                "forward_launches": rows[0]["forward_launches"],
                "forward_rows": rows[0]["forward_rows"],
                "forward_tokens": rows[0]["forward_tokens"],
            }
        baseline_seconds = summary["baseline"]["median_seconds"]
        for values in summary.values():
            values["cost_vs_baseline"] = values["median_seconds"] / baseline_seconds
        if "legacy_bon4" in summary:
            legacy_seconds = summary["legacy_bon4"]["median_seconds"]
            for values in summary.values():
                values["speedup_vs_legacy_bon4"] = legacy_seconds / values["median_seconds"]

        output = {
            "model": str(cfg.model.name_or_path),
            "prompt_tokens": int(prompt.shape[1]),
            "generation": {
                "steps": steps,
                "gen_length": args.gen_length,
                "block_length": block_length,
                "temperature": args.temperature,
            },
            "seed": args.seed,
            "zero_temperature_identity": zero_temperature_identity,
            "projection_zero_temperature_identity": (
                projection_zero_temperature_identity
            ),
            "summary": summary,
            "records": records,
        }
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        logger.info("wrote %s", output_path)
    finally:
        counter.remove()


if __name__ == "__main__":
    main()
