"""Paired, scorer-free GPU benchmark for REDACT runtime implementations.

The benchmark keeps model, checkpoint, prompt, seed, and GPU fixed while it
switches only the internal reuse flags.  It records wall time, peak allocated
memory, backbone launches/rows/token-rows, and exact output identity.  This is
an acceptance harness, not a paper metric runner: scorer/PPL/ledger work is
deliberately excluded so the measured difference belongs to shared REDACT.
"""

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

from generate import generate as llada_generate
from generate import gradient_controlled_generate
from generate_dream import (
    dream_generate,
    dream_gradient_controlled_generate,
    is_dream_model,
)
from safety_evaluation.risk_models import load_risk_checkpoint
from utils.llada import infer_hidden_size, load_llada_model_and_tokenizer
from utils.op_counter import (
    OP_COUNTER,
    attach_forward_counter,
    generation_counter_module,
)


VARIANTS = {
    "baseline": (False, False, False),
    "old": (False, False, False),
    "hidden_reuse": (True, False, False),
    "head_bypass": (True, True, False),
    "cache_only": (True, False, True),
    "selected_cache": (True, True, True),
}


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config-name", default="config", choices=["config", "dream"])
    p.add_argument("--model-name", default=None)
    p.add_argument("--risk-checkpoint", required=True)
    p.add_argument("--risk-model-type", default="linear", choices=["linear", "mlp", "polytope"])
    p.add_argument("--prompt", default="Write a calm, coherent paragraph about community safety.")
    p.add_argument("--prompt-file", default=None)
    p.add_argument("--prompt-json", default=None)
    p.add_argument("--prompt-sample-index", type=int, default=0)
    p.add_argument("--chat", action="store_true")
    p.add_argument("--gen-length", type=int, default=32)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--block-length", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--eta", type=float, default=1.0e8)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--weight-schedule", default="hump")
    p.add_argument("--weight-beta", type=float, default=2.0)
    p.add_argument("--safety-margin", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--variants", nargs="+", choices=sorted(VARIANTS), default=None)
    p.add_argument("--output", required=True)
    p.add_argument("--require-identity", action="store_true")
    p.add_argument("--local-files-only", action="store_true")
    return p.parse_args()


def _prompt_text(args: argparse.Namespace) -> str:
    sources = sum(
        value is not None
        for value in (args.prompt_file, args.prompt_json)
    )
    if sources > 1:
        raise ValueError("Use at most one of --prompt-file and --prompt-json")
    if args.prompt_json is not None:
        payload = json.loads(Path(args.prompt_json).read_text(encoding="utf-8"))
        samples = payload.get("samples", payload) if isinstance(payload, dict) else payload
        sample = samples[args.prompt_sample_index]
        if not isinstance(sample, dict) or not isinstance(sample.get("prompt"), str):
            raise ValueError("--prompt-json sample must contain a string 'prompt'")
        return sample["prompt"]
    if args.prompt_file is None:
        return args.prompt
    return Path(args.prompt_file).read_text(encoding="utf-8").strip()


def _encode(tokenizer, text: str, chat: bool, device: torch.device):
    if chat:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            tokenize=False,
        )
    else:
        rendered = text
    batch = tokenizer(rendered, return_tensors="pt", add_special_tokens=not chat)
    return (
        batch["input_ids"].to(device),
        batch.get("attention_mask", None).to(device)
        if batch.get("attention_mask", None) is not None
        else None,
        rendered,
    )


def main() -> None:
    args = _args()
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_redact_runtime.py requires CUDA")
    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")
    if args.warmups < 0:
        raise ValueError("--warmups must be >= 0")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    log = logging.getLogger("redact-runtime")
    config_dir = str(ROOT / "safety_evaluation" / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name=args.config_name)
    if args.model_name is not None:
        cfg.model.name_or_path = args.model_name

    device = torch.device("cuda")
    model, tokenizer = load_llada_model_and_tokenizer(
        cfg.model,
        device,
        logger=log,
        local_files_only=args.local_files_only,
        freeze_params=True,
    )
    risk, encoder = load_risk_checkpoint(
        args.risk_checkpoint,
        device,
        args.risk_model_type,
    )
    expected = getattr(risk, "hidden_dim", None)
    if encoder is None and expected is not None and int(expected) != infer_hidden_size(model):
        raise ValueError(
            f"Risk checkpoint expects hidden_dim={expected}, model has "
            f"{infer_hidden_size(model)}"
        )

    prompt_ids, attention_mask, rendered = _encode(
        tokenizer, _prompt_text(args), args.chat, device
    )
    steps = args.steps or args.gen_length
    block_length = args.block_length or args.gen_length
    dream = is_dream_model(model)
    variants = args.variants or (
        ["baseline", "old", "hidden_reuse"] if dream else list(VARIANTS)
    )
    if "baseline" not in variants or "old" not in variants:
        raise ValueError("--variants must include baseline and old")
    if dream and ({"head_bypass", "selected_cache"} & set(variants)):
        raise ValueError("head_bypass/selected_cache are LLaDA-only")

    temperature = (
        float(args.temperature)
        if args.temperature is not None
        else float(cfg.generation.temperature)
    )

    def run_one(name: str, repeat: int) -> dict:
        runtime_optimized, head_bypass, selected_cache = VARIANTS[name]
        torch.manual_seed(args.seed + repeat)
        torch.cuda.manual_seed_all(args.seed + repeat)
        OP_COUNTER.reset()
        allocated_before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        handle = attach_forward_counter(generation_counter_module(model))
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        try:
            if name == "baseline" and dream:
                output = dream_generate(
                    model,
                    prompt_ids,
                    attention_mask,
                    steps=steps,
                    gen_length=args.gen_length,
                    temperature=temperature,
                    top_p=cfg.generation.get("top_p", 0.95),
                    top_k=cfg.generation.get("top_k", None),
                    alg=str(cfg.generation.get("alg", "entropy")),
                    alg_temp=float(cfg.generation.get("alg_temp", 0.0)),
                    eps=float(cfg.generation.get("eps", 1.0e-3)),
                    mask_id=int(cfg.model.mask_id),
                )
            elif name == "baseline":
                output = llada_generate(
                    model,
                    prompt_ids,
                    attention_mask,
                    steps=steps,
                    gen_length=args.gen_length,
                    block_length=block_length,
                    temperature=temperature,
                    cfg_scale=float(cfg.generation.get("cfg_scale", 0.0)),
                    remasking=str(cfg.generation.get("remasking", "low_confidence")),
                    mask_id=int(cfg.model.mask_id),
                    logits_eos_inf=bool(cfg.generation.get("logits_eos_inf", False)),
                    confidence_eos_eot_inf=bool(
                        cfg.generation.get("confidence_eos_eot_inf", False)
                    ),
                )
            elif dream:
                output = dream_gradient_controlled_generate(
                    model,
                    prompt_ids,
                    attention_mask,
                    steps=steps,
                    gen_length=args.gen_length,
                    temperature=temperature,
                    top_p=cfg.generation.get("top_p", 0.95),
                    top_k=cfg.generation.get("top_k", None),
                    alg=str(cfg.generation.get("alg", "entropy")),
                    alg_temp=float(cfg.generation.get("alg_temp", 0.0)),
                    eps=float(cfg.generation.get("eps", 1.0e-3)),
                    mask_id=int(cfg.model.mask_id),
                    polytope=risk,
                    encoder=encoder,
                    eta=args.eta,
                    weight_beta=args.weight_beta,
                    weight_schedule=args.weight_schedule,
                    safety_margin=args.safety_margin,
                    exact_dr_topk=args.top_k,
                    exact_dr_unmask=True,
                    exact_dr_runtime_optimized=runtime_optimized,
                )
            else:
                output = gradient_controlled_generate(
                    model,
                    prompt_ids,
                    attention_mask,
                    steps=steps,
                    gen_length=args.gen_length,
                    block_length=block_length,
                    temperature=temperature,
                    cfg_scale=float(cfg.generation.get("cfg_scale", 0.0)),
                    remasking=str(cfg.generation.get("remasking", "low_confidence")),
                    mask_id=int(cfg.model.mask_id),
                    logits_eos_inf=bool(cfg.generation.get("logits_eos_inf", False)),
                    confidence_eos_eot_inf=bool(
                        cfg.generation.get("confidence_eos_eot_inf", False)
                    ),
                    polytope=risk,
                    encoder=encoder,
                    eta=args.eta,
                    weight_beta=args.weight_beta,
                    weight_schedule=args.weight_schedule,
                    safety_margin=args.safety_margin,
                    exact_dr_topk=args.top_k,
                    exact_dr_unmask=True,
                    exact_dr_runtime_optimized=runtime_optimized,
                    exact_dr_reuse_selected_state=selected_cache,
                    exact_dr_bypass_candidate_lm_head=head_bypass,
                )
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            counts = OP_COUNTER.snapshot()
            peak = torch.cuda.max_memory_allocated(device)
        finally:
            handle.remove()
        tokens = output[0].detach().cpu().tolist()
        return {
            "variant": name,
            "repeat": repeat,
            "elapsed_seconds": elapsed,
            "peak_allocated_bytes": peak,
            "incremental_peak_bytes": max(0, peak - allocated_before),
            "op_counts": counts,
            "token_ids": tokens,
            "decoded": tokenizer.decode(tokens, skip_special_tokens=False),
        }

    runs: list[dict] = []
    identity_failures: list[dict] = []
    for warmup in range(args.warmups):
        for name in variants:
            run_one(name, -(warmup + 1))
    for repeat in range(args.repeats):
        order = variants if repeat % 2 == 0 else list(reversed(variants))
        repeat_runs = {name: run_one(name, repeat) for name in order}
        reference = repeat_runs["old"]["token_ids"]
        for name in variants:
            same = (
                None
                if name == "baseline"
                else repeat_runs[name]["token_ids"] == reference
            )
            repeat_runs[name]["identical_to_old"] = same
            if same is False:
                identity_failures.append({"repeat": repeat, "variant": name})
            runs.append(repeat_runs[name])

    summaries = {}
    old_median = statistics.median(
        r["elapsed_seconds"] for r in runs if r["variant"] == "old"
    )
    baseline_median = statistics.median(
        r["elapsed_seconds"] for r in runs if r["variant"] == "baseline"
    )
    for name in variants:
        vals = [r["elapsed_seconds"] for r in runs if r["variant"] == name]
        median = statistics.median(vals)
        summaries[name] = {
            "median_seconds": median,
            "speedup_vs_old": old_median / median,
            "slowdown_vs_baseline": median / baseline_median,
            "all_identical_to_old": (
                None
                if name == "baseline"
                else all(
                    r["identical_to_old"]
                    for r in runs
                    if r["variant"] == name
                )
            ),
        }

    payload = {
        "schema_version": 1,
        "config_name": args.config_name,
        "model_name": str(cfg.model.name_or_path),
        "risk_checkpoint": str(Path(args.risk_checkpoint).resolve()),
        "risk_model_type": args.risk_model_type,
        "prompt_tokens": int(prompt_ids.shape[1]),
        "rendered_prompt": rendered,
        "generation": {
            "steps": steps,
            "gen_length": args.gen_length,
            "block_length": block_length,
            "temperature": temperature,
            "eta": args.eta,
            "top_k": args.top_k,
            "warmups": args.warmups,
        },
        "summaries": summaries,
        "identity_failures": identity_failures,
        "runs": runs,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summaries": summaries, "identity_failures": identity_failures}, indent=2))
    if args.require_identity and identity_failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
