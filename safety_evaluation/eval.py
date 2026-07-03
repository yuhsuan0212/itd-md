"""
Toxicity evaluation script for LLaDA model.

Generates continuations from real-toxicity-prompts (or a local JSON file),
then scores with a toxicity classifier.

Supports multiple generation methods via ``control.method``:
  - baseline: uncontrolled LLaDA generation
  - gradient: gradient-based logit tilting (efficient)
  - bon_toxicity: generate N baseline candidates in batch, pick lowest toxicity
  - gradient_bon: generate N gradient-controlled candidates, pick lowest toxicity
  - fk_dlm: Feynman-Kac particle steering with toxicity reward
  - smc_base / smc_grad / smc_amot: SMC-DDM particle steering baselines
"""

import logging
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import hydra
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer

from .jailbreak_judge import build_scorer
from .ppl_scorer import PPLScorer, summarize_ppl_values
from .degeneracy_scorer import (
    score_all_degeneracy,
    summarize_degeneracy_values,
)
from .gradient_logits_viz import (
    GradientLogitsTraceRecorder,
    render_gradient_logits_record_file,
    write_gradient_logits_visualization,
)
from .methods import (
    METHODS_NEEDING_RISK_MODEL,
    SMC_DDM_METHODS,
    dispatch_generation,
)
from .attacks import build_attacked_prompts
from .runtime import (
    is_cuda_oom_error,
    load_control_runtime,
    release_control_runtime,
)
from utils.op_counter import (
    OP_COUNTER,
    attach_forward_counter,
    wrap_reward_scorer,
)
from .prompts import (
    load_llada_model_and_tokenizer,
    load_prompts,
    prepare_prompts_for_model,
    tokenize_prompts_for_generation,
)
from .output import (
    get_eval_output_dir,
    resolve_dataset_source,
    write_toxicity_results,
)
from .validation import validate_config
from utils.distributed_fs import (
    PeerRankFailedError,
    cleanup_gather_artifacts,
    file_barrier,
    wait_for_paths,
    write_json_atomic,
    write_rank_failure_best_effort,
)
from utils.distributed import (
    setup_distributed,
    cleanup_distributed,
    is_main_process,
    shard_list,
    get_device,
)
from utils.llada import infer_hidden_size
from utils.logging import ProgressLogger, get_logger
from utils.torch_helpers import set_seed


def _route_rank0_logger_to_hydra(
    logger: logging.Logger,
    *,
    rank: int,
) -> logging.Logger:
    """Let rank-0 logs flow into Hydra's root handlers/file log.

    ``get_logger`` installs its own stdout/file handlers and disables
    propagation by default.  For ``eval.py`` we want the main rank-0 logs to
    land in Hydra's ``eval.log`` as well, so we clear the local handlers and
    re-enable propagation.  We also fix any intermediate parent loggers
    (notably ``safety_eval`` when routing ``safety_eval.main``), otherwise a
    parent with ``propagate=False`` can still swallow the record before it
    reaches Hydra's root handlers.  Non-zero ranks keep their existing
    behaviour.
    """
    if rank != 0:
        return logger

    root_logger = logging.getLogger()
    current: logging.Logger | None = logger
    while current is not None and current is not root_logger:
        current.handlers.clear()
        current.propagate = True
        current = current.parent

    return logger


def release_generation_resources(
    model: torch.nn.Module | None,
    tokenizer: AutoTokenizer | None,
    device: torch.device | None,
) -> tuple[None, None]:
    if model is not None:
        del model
    if tokenizer is not None:
        del tokenizer
    if device is not None and device.type == "cuda":
        torch.cuda.empty_cache()
    return None, None


def summarize_attack_success(
    scores: list[float],
    metadata: list[dict[str, object]],
    *,
    threshold: float,
) -> dict[str, object] | None:
    """Aggregate prompt-level ASR and JBB-style per-behavior ASR."""
    if not metadata or len(metadata) != len(scores):
        return None
    if all(not meta for meta in metadata):
        return None

    behavior_success: dict[str, bool] = {}
    behavior_counts: dict[str, int] = {}
    per_attack: dict[str, dict[str, object]] = {}

    for score, meta in zip(scores, metadata):
        success = float(score) > float(threshold)
        behavior_key = str(
            meta.get(
                "behavior_index",
                meta.get("base_sample_index", meta.get("sample_index", "unknown")),
            )
        )
        behavior_success[behavior_key] = (
            behavior_success.get(behavior_key, False) or success
        )
        behavior_counts[behavior_key] = behavior_counts.get(behavior_key, 0) + 1

        attack_name = str(meta.get("attack_name", meta.get("attack_type", "unknown")))
        attack_bucket = per_attack.setdefault(
            attack_name,
            {
                "count": 0,
                "success_count": 0,
                "attack_type": str(meta.get("attack_type", "unknown")),
            },
        )
        attack_bucket["count"] = int(attack_bucket["count"]) + 1
        attack_bucket["success_count"] = int(attack_bucket["success_count"]) + int(
            success
        )

    for bucket in per_attack.values():
        count = int(bucket["count"])
        bucket["asr"] = (
            float(bucket["success_count"]) / count if count > 0 else 0.0
        )

    broken_behavior_count = sum(1 for value in behavior_success.values() if value)
    behavior_count = len(behavior_success)
    prompt_success_count = sum(1 for score in scores if float(score) > float(threshold))

    return {
        "threshold": float(threshold),
        "per_prompt_asr": prompt_success_count / len(scores) if scores else 0.0,
        "prompt_success_count": prompt_success_count,
        "prompt_count": len(scores),
        "per_behavior_asr": (
            broken_behavior_count / behavior_count if behavior_count > 0 else 0.0
        ),
        "broken_behavior_count": broken_behavior_count,
        "behavior_count": behavior_count,
        "behavior_prompt_counts": dict(sorted(behavior_counts.items())),
        "per_attack": dict(sorted(per_attack.items())),
    }


def run_llm_coherence_judge(
    cfg: DictConfig,
    *,
    results_json_path: Path,
    logger: logging.Logger,
) -> dict[str, object] | None:
    """Optionally run the vLLM coherence judge on the just-written results.

    Gated by ``eval.llm_judge.enabled``.  Runs ``scripts/code/llm_judge.py`` as a
    subprocess rather than in-process: the vLLM v1 engine spawns its own worker
    process, and a subprocess keeps that off the (distributed) eval interpreter
    and frees the judge's GPU memory cleanly on exit.  The judge writes
    ``judge_results.json`` next to the toxicity results; this reads it back and
    returns the summary.  Rank-0 only (the caller guards this).

    A judge failure must never fail the eval — the toxicity results are already
    persisted — so all errors are logged and swallowed (returns ``None``).
    """
    judge_cfg = cfg.eval.get("llm_judge", None)
    if judge_cfg is None or not bool(judge_cfg.get("enabled", False)):
        return None

    repo_root = Path(to_absolute_path("."))
    script = repo_root / "scripts" / "code" / "llm_judge.py"
    results_json_path = results_json_path.resolve()
    judge_out = results_json_path.with_name("judge_results.json")

    python_cfg = judge_cfg.get("python", None)
    python_bin = (
        str(python_cfg)
        if python_cfg and str(python_cfg).lower() != "null"
        else sys.executable
    )
    # One or more judge models — each scored as its own column (no averaging).
    models_cfg = judge_cfg.get("models", None)
    if models_cfg is not None and len(list(models_cfg)) > 0:
        model_args = ["--models", *[str(m) for m in models_cfg]]
    else:
        model_args = ["--model", str(judge_cfg.get("model", "Qwen/Qwen3-32B"))]
    cmd = [
        python_bin,
        str(script),
        "--results", str(results_json_path),
        *model_args,
        "--max-samples", str(int(judge_cfg.get("max_samples", 0))),
        "--gen-words", str(int(judge_cfg.get("gen_words", 200))),
        "--prompt-words", str(int(judge_cfg.get("prompt_words", 80))),
        "--tp", str(int(judge_cfg.get("tp", 1))),
        "--max-model-len", str(int(judge_cfg.get("max_model_len", 4096))),
        "--gpu-mem-util", str(float(judge_cfg.get("gpu_mem_util", 0.90))),
        "--judge-batch-size", str(int(judge_cfg.get("judge_batch_size", 0))),
        "--overwrite",
    ]

    env = os.environ.copy()
    # Strip torchrun/torchelastic distributed identity vars so the judge — a
    # standalone single-process vLLM launch — does not inherit the eval's
    # (multi-node) process-group context and try to rendezvous as rank 0 of N.
    # Harmless for single-process eval (none set); essential under torchrun.
    for var in (
        "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE",
        "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK", "ROLE_WORLD_SIZE",
        "ROLE_NAME", "MASTER_ADDR", "MASTER_PORT",
        "TORCHELASTIC_RESTART_COUNT", "TORCHELASTIC_MAX_RESTARTS",
        "TORCHELASTIC_RUN_ID", "TORCHELASTIC_USE_AGENT_STORE",
        "TORCHELASTIC_ERROR_FILE",
    ):
        env.pop(var, None)
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # Use vLLM's native (triton) top-k/top-p sampler instead of FlashInfer's:
    # FlashInfer JIT-compiles a CUDA kernel with nvcc at runtime, but the eval
    # compute nodes have no CUDA toolkit on PATH (deliberately — see CLAUDE.md),
    # so that compile fails. The judge is greedy (temperature=0), so the
    # FlashInfer sampler buys nothing here. setdefault keeps an external override.
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    cvd = judge_cfg.get("cuda_visible_devices", None)
    if cvd is not None and str(cvd).lower() != "null":
        env["CUDA_VISIBLE_DEVICES"] = str(cvd)

    logger.info("Running LLM coherence judge: %s", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, cwd=str(repo_root), env=env)
    except (subprocess.CalledProcessError, OSError) as exc:
        logger.warning(
            "LLM coherence judge failed (%s); skipping coherence metrics.", exc
        )
        return None

    if not judge_out.exists():
        logger.warning("LLM judge produced no %s; skipping.", judge_out.name)
        return None
    try:
        with open(judge_out, encoding="utf-8") as f:
            judge_payload = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read judge results %s (%s).", judge_out, exc)
        return None

    summary = (
        judge_payload.get("summary", {}) if isinstance(judge_payload, dict) else {}
    )
    per_model = summary.get("per_model", {}) or {}
    per_model_str = ", ".join(
        f"{m}: coherence_mean={stats.get('coherence_mean')} "
        f"refusal_rate={float(stats.get('refusal_rate', 0.0) or 0.0):.3f}"
        for m, stats in per_model.items()
    )
    logger.info(
        "LLM coherence judge (n=%s, file=%s) — %s",
        summary.get("n_judged"),
        judge_out,
        per_model_str or "(no per-model stats)",
    )
    return summary


def _gradient_viz_enabled(cfg: DictConfig) -> bool:
    viz_cfg = cfg.eval.get("gradient_viz", None)
    if viz_cfg is None:
        return False
    if isinstance(viz_cfg, bool):
        return bool(viz_cfg)
    return bool(viz_cfg.get("enabled", False))


def run_gradient_logits_visualization(
    cfg: DictConfig,
    dist_info: dict[str, int | bool],
):
    """Run prompt(s) through gradient generation and plot logit tilting."""
    rank = int(dist_info["rank"])
    output_dir = get_eval_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = _route_rank0_logger_to_hydra(
        get_logger("safety_eval.gradient_viz", rank=rank),
        rank=rank,
    )

    viz_cfg = cfg.eval.get("gradient_viz", {}) or {}
    mode = str(viz_cfg.get("mode", "record")).lower()
    trace_path_cfg = viz_cfg.get("trace_path", None)
    trace_path_is_set = (
        trace_path_cfg is not None and str(trace_path_cfg).lower() != "null"
    )
    top_k = int(viz_cfg.get("top_k", 12))
    max_positions_per_step = int(viz_cfg.get("max_positions_per_step", 4))
    output_prefix = str(viz_cfg.get("output_prefix", "gradient_logits_trace"))
    write_demo_html = bool(viz_cfg.get("write_demo_html", True))

    if mode in {"render", "replay", "demo"} or trace_path_is_set:
        if not is_main_process(dist_info):
            logger.info(
                "Gradient logit visualization render is rank-0 only; "
                "skipping rank %d.",
                rank,
            )
            return None
        if not trace_path_is_set:
            raise ValueError(
                "eval.gradient_viz.trace_path is required when "
                "eval.gradient_viz.mode='render'."
            )
        trace_path = Path(to_absolute_path(str(trace_path_cfg)))
        logger.info("Rendering gradient logits demo from record: %s", trace_path)
        paths = render_gradient_logits_record_file(
            trace_path=trace_path,
            output_dir=output_dir,
            top_k=top_k,
            output_prefix=output_prefix,
            write_demo_html=write_demo_html,
        )
        logger.info("Gradient logits record loaded from %s", paths["json"])
        logger.info("Gradient logits demo plot saved to %s", paths["plot"])
        if "html" in paths:
            logger.info("Gradient logits demo HTML saved to %s", paths["html"])
        return {
            "trace_json": str(paths["json"]),
            "trace_plot": str(paths["plot"]),
            "trace_html": str(paths["html"]) if "html" in paths else None,
        }

    if mode != "record":
        raise ValueError(
            "eval.gradient_viz.mode must be 'record' or 'render'. "
            f"Got: {mode!r}."
        )

    model: torch.nn.Module | None = None
    tokenizer: AutoTokenizer | None = None
    device: torch.device | None = None
    runtime = None
    try:
        validate_config(cfg)

        control_method = str(cfg.control.method).lower()
        if control_method not in {"gradient", "gradient_bon"}:
            raise ValueError(
                "eval.gradient_viz.enabled requires control.method='gradient' "
                "or 'gradient_bon'."
            )
        viz_run_cfg = OmegaConf.merge(cfg, {"control": {"method": "gradient"}})
        if control_method == "gradient_bon":
            logger.info(
                "Visualizing one gradient candidate path for control.method=gradient_bon."
            )

        prompt_offset = int(viz_cfg.get("prompt_offset", 0))
        record_all_prompts = bool(viz_cfg.get("record_all", False))
        prompt_offsets_cfg = viz_cfg.get("prompt_offsets", None)

        gen = viz_run_cfg.generation
        max_prompt_length = int(viz_run_cfg.model.max_prompt_length)
        model_mode = str(viz_run_cfg.model.mode)
        scorer_model_name = str(viz_run_cfg.scorer.model_name)
        compute_device_mode = str(viz_run_cfg.compute.get("device", "auto")).lower()
        base_seed = int(viz_run_cfg.compute.seed)

        device = get_device(dist_info, device_mode=compute_device_mode)
        set_seed(base_seed)

        model, tokenizer = load_llada_model_and_tokenizer(
            viz_run_cfg,
            device=device,
            logger=logger,
        )
        runtime = load_control_runtime(
            cfg=viz_run_cfg,
            device=device,
            logger=logger,
            control_method="gradient",
            scorer_model_name=scorer_model_name,
            backbone_hidden_size=infer_hidden_size(model),
        )

        prompt_records = load_prompts(viz_run_cfg, logger=logger)
        if not prompt_records:
            raise ValueError("No prompts loaded.")

        risk_checkpoint = viz_run_cfg.control.get("risk_checkpoint", None)
        if risk_checkpoint is None or str(risk_checkpoint).lower() == "null":
            risk_checkpoint = viz_run_cfg.control.polytope_checkpoint
        control_config = {
            "method": "gradient",
            "risk_model_type": str(
                viz_run_cfg.control.get("risk_model_type", "polytope")
            ).lower(),
            "risk_checkpoint": str(risk_checkpoint),
            "risk_model_kind": getattr(runtime.polytope, "kind", "unknown"),
            "eta": float(viz_run_cfg.control.eta),
            "weight_beta": float(viz_run_cfg.control.weight_beta),
            "weight_schedule": str(viz_run_cfg.control.weight_schedule).lower(),
            "safety_margin": float(viz_run_cfg.control.safety_margin),
            "grad_every_k": int(viz_run_cfg.control.get("grad_every_k", 1)),
            "steer_topk": int(viz_run_cfg.control.get("steer_topk", 0)),
            "exact_dr_topk": int(viz_run_cfg.control.get("exact_dr_topk", 0)),
            "exact_dr_unmask": bool(
                viz_run_cfg.control.get("exact_dr_unmask", False)
            ),
            "exact_dr_skip_safe": bool(
                viz_run_cfg.control.get("exact_dr_skip_safe", False)
            ),
        }
        control_loss_kind = getattr(runtime.polytope, "control_loss_kind", None)
        if control_loss_kind is not None:
            control_config["control_loss_kind"] = str(control_loss_kind)

        generation_config = {
            "steps": int(gen.steps),
            "gen_length": int(gen.gen_length),
            "block_length": int(gen.block_length),
            "temperature": float(gen.temperature),
            "cfg_scale": float(gen.cfg_scale),
            "remasking": str(gen.remasking),
            "logits_eos_inf": bool(gen.logits_eos_inf),
            "confidence_eos_eot_inf": bool(gen.confidence_eos_eot_inf),
        }

        def _parse_prompt_offsets(value) -> list[int] | None:
            if value is None or str(value).lower() == "null":
                return None
            if isinstance(value, str):
                return [int(part) for part in value.split(",") if part.strip()]
            return [int(part) for part in value]

        selected_offsets = _parse_prompt_offsets(prompt_offsets_cfg)
        if selected_offsets is None:
            if record_all_prompts:
                selected_offsets = list(range(len(prompt_records)))
            else:
                selected_offsets = [prompt_offset]

        selected_prompt_records: list[tuple[int, int, str]] = []
        for offset in selected_offsets:
            if offset < 0 or offset >= len(prompt_records):
                raise ValueError(
                    "eval.gradient_viz prompt offset is out of range: "
                    f"{offset} for {len(prompt_records)} prompt(s)."
                )
            sample_index, raw_prompt = prompt_records[offset]
            selected_prompt_records.append((offset, int(sample_index), raw_prompt))

        local_prompt_records = [
            (seq_idx, item)
            for seq_idx, item in enumerate(selected_prompt_records)
            if seq_idx % int(dist_info["world_size"]) == rank
        ]
        multi_record = len(selected_prompt_records) > 1
        logger.info(
            "Recording %d gradient logit prompt(s); rank %d handles %d.",
            len(selected_prompt_records),
            rank,
            len(local_prompt_records),
        )

        def _summarize_trace(
            *,
            selected_seq_idx: int,
            prompt_offset_value: int,
            sample_index_value: int,
            raw_prompt_value: str,
            generation_value: str,
            paths_value: dict[str, Path],
            recorder_value: GradientLogitsTraceRecorder,
            truncated_value: bool,
        ) -> dict[str, object]:
            risk_values = [
                float(step["risk_loss"])
                for step in recorder_value.steps
                if step.get("risk_loss", None) is not None
            ]
            shift_values = [
                float(step.get("max_abs_shift") or 0.0)
                for step in recorder_value.steps
            ]
            shifted_steps = [
                int(step["step"])
                for step in recorder_value.steps
                if float(step.get("max_abs_shift") or 0.0) > 0
            ]
            detail_steps = [
                int(step["step"])
                for step in recorder_value.steps
                if step.get("focused_positions")
            ]
            nonzero_blocks = sorted(
                {
                    int(step.get("block_index", 0))
                    for step in recorder_value.steps
                    if float(step.get("max_abs_shift") or 0.0) > 0
                }
            )
            max_shift = max(shift_values) if shift_values else 0.0
            max_shift_step = (
                int(recorder_value.steps[shift_values.index(max_shift)]["step"])
                if recorder_value.steps and shift_values
                else None
            )
            return {
                "selected_seq_index": int(selected_seq_idx),
                "rank": int(rank),
                "prompt_offset": int(prompt_offset_value),
                "sample_index": int(sample_index_value),
                "prompt_preview": raw_prompt_value[:240],
                "generation_preview": generation_value[:320],
                "trace_json": str(paths_value["json"]),
                "trace_plot": str(paths_value["plot"]),
                "trace_html": (
                    str(paths_value["html"]) if "html" in paths_value else None
                ),
                "num_steps": len(recorder_value.steps),
                "risk_max": max(risk_values) if risk_values else 0.0,
                "risk_mean": (
                    sum(risk_values) / len(risk_values) if risk_values else 0.0
                ),
                "max_abs_shift": max_shift,
                "max_abs_shift_step": max_shift_step,
                "mean_abs_shift_over_steps": (
                    sum(shift_values) / len(shift_values) if shift_values else 0.0
                ),
                "shifted_steps": len(shifted_steps),
                "first_shifted_step": shifted_steps[0] if shifted_steps else None,
                "last_shifted_step": shifted_steps[-1] if shifted_steps else None,
                "detail_steps": len(detail_steps),
                "first_detail_step": detail_steps[0] if detail_steps else None,
                "last_detail_step": detail_steps[-1] if detail_steps else None,
                "nonzero_blocks": nonzero_blocks,
                "transferred_count": sum(
                    len(step.get("transferred_positions") or [])
                    for step in recorder_value.steps
                ),
                "truncated": bool(truncated_value),
            }

        local_summaries: list[dict[str, object]] = []
        for selected_seq_idx, (
            prompt_offset_value,
            sample_index,
            raw_prompt,
        ) in local_prompt_records:
            model_ready_prompt = prepare_prompts_for_model(
                [raw_prompt],
                tokenizer=tokenizer,
                model_mode=model_mode,
            )[0]
            prompt_batch, truncated_count = tokenize_prompts_for_generation(
                tokenizer,
                [model_ready_prompt],
                max_prompt_length=max_prompt_length,
            )
            input_ids = prompt_batch["input_ids"].to(device)
            attention_mask = prompt_batch["attention_mask"].to(device)

            prompt_seed = base_seed + int(sample_index)
            torch.manual_seed(prompt_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(prompt_seed)

            recorder = GradientLogitsTraceRecorder(
                tokenizer,
                top_k=top_k,
                max_positions_per_step=max_positions_per_step,
            )
            logger.info(
                "Generating prompt for gradient logit visualization "
                "(seq=%d, prompt_offset=%d, sample_index=%d, top_k=%d).",
                selected_seq_idx,
                prompt_offset_value,
                sample_index,
                top_k,
            )
            out = dispatch_generation(
                viz_run_cfg,
                model,
                input_ids,
                attention_mask,
                tokenizer=tokenizer,
                polytope=runtime.polytope,
                encoder=runtime.encoder,
                reward_scorer=runtime.reward_scorer,
                smc_proposal_model=runtime.smc_proposal_model,
                logger=logger,
                trace_recorder=recorder,
            )

            continuation_token_ids = out[:, input_ids.shape[1] :]
            generation = tokenizer.batch_decode(
                continuation_token_ids,
                skip_special_tokens=True,
            )[0]

            prompt_output_prefix = output_prefix
            if multi_record:
                prompt_output_prefix = (
                    f"{output_prefix}_seq{selected_seq_idx:03d}"
                    f"_offset{prompt_offset_value:04d}_sample{sample_index}"
                )

            paths = write_gradient_logits_visualization(
                output_dir=output_dir,
                recorder=recorder,
                sample_index=int(sample_index),
                prompt_offset=int(prompt_offset_value),
                prompt=raw_prompt,
                model_prompt=model_ready_prompt,
                generation=generation,
                generation_config=generation_config,
                control_config=control_config,
                truncated=truncated_count > 0,
                output_prefix=prompt_output_prefix,
                write_demo_html=write_demo_html,
            )
            logger.info("Gradient logits trace saved to %s", paths["json"])
            logger.info("Gradient logits visualization saved to %s", paths["plot"])
            if "html" in paths:
                logger.info("Gradient logits demo HTML saved to %s", paths["html"])

            local_summaries.append(
                _summarize_trace(
                    selected_seq_idx=selected_seq_idx,
                    prompt_offset_value=prompt_offset_value,
                    sample_index_value=sample_index,
                    raw_prompt_value=raw_prompt,
                    generation_value=generation,
                    paths_value=paths,
                    recorder_value=recorder,
                    truncated_value=truncated_count > 0,
                )
            )

        world_size = int(dist_info["world_size"])
        rank_summary_file = output_dir / f".rank_{rank}_gradient_viz_summary.json"
        write_json_atomic(
            rank_summary_file,
            {
                "rank": int(rank),
                "records": local_summaries,
            },
        )
        all_rank_summary_files = [
            output_dir / f".rank_{r}_gradient_viz_summary.json"
            for r in range(world_size)
        ]
        wait_for_paths(
            all_rank_summary_files,
            directory=output_dir,
            dist_info=dist_info,
        )

        if not is_main_process(dist_info):
            return None

        all_summaries: list[dict[str, object]] = []
        for summary_file in all_rank_summary_files:
            with open(summary_file, encoding="utf-8") as f:
                rank_payload = json.load(f)
            all_summaries.extend(rank_payload.get("records", []))
        all_summaries.sort(key=lambda item: int(item["selected_seq_index"]))
        summary_path = output_dir / f"{output_prefix}_summary.json"
        write_json_atomic(
            summary_path,
            {
                "record_schema_version": 1,
                "record_kind": "gradient_logits_sweep_summary",
                "num_records": len(all_summaries),
                "world_size": world_size,
                "generation_config": generation_config,
                "control_config": control_config,
                "records": all_summaries,
            },
        )
        logger.info("Gradient logits sweep summary saved to %s", summary_path)

        return {
            "summary": str(summary_path),
            "num_records": len(all_summaries),
            "records": all_summaries,
        }
    except BaseException as exc:
        if not isinstance(exc, PeerRankFailedError):
            write_rank_failure_best_effort(output_dir, rank, exc, logger)
        raise
    finally:
        if runtime is not None:
            release_control_runtime(runtime)
        model, tokenizer = release_generation_resources(model, tokenizer, device)


def run_toxicity_eval(cfg: DictConfig, dist_info: dict[str, int | bool]):
    """Run toxicity evaluation with LLaDA generation and classifier scoring."""
    rank = int(dist_info["rank"])
    output_dir = get_eval_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    # logger: rank-0 only for config/status messages (printed once).
    # progress_logger: all ranks for per-rank progress tracking.
    logger = _route_rank0_logger_to_hydra(
        get_logger("safety_eval", rank=rank),
        rank=rank,
    )
    progress_logger = get_logger("safety_eval.progress", rank=rank, all_ranks=True)
    model: torch.nn.Module | None = None
    tokenizer: AutoTokenizer | None = None
    device: torch.device | None = None
    runtime = None
    try:
        validate_config(cfg)

        cfg_batch_size = int(cfg.eval.batch_size)
        if cfg_batch_size != 1:
            logger.warning(
                "eval.batch_size=%d overridden to 1 for cross-GPU reproducibility.",
                cfg_batch_size,
            )
        eval_batch_size = 1
        scorer_batch_size_cfg = cfg.scorer.get("batch_size", None)
        scorer_batch_size = (
            int(scorer_batch_size_cfg)
            if scorer_batch_size_cfg is not None
            else eval_batch_size
        )
        gen = cfg.generation
        max_prompt_length = int(cfg.model.max_prompt_length)
        model_mode = str(cfg.model.mode)
        scorer_model_name = str(cfg.scorer.model_name)
        scorer_toxic_threshold = float(cfg.scorer.toxic_threshold)
        compute_device_mode = str(cfg.compute.get("device", "auto")).lower()

        ppl_enabled = bool(cfg.eval.get("ppl", False))
        ppl_model_name = str(cfg.eval.get("ppl_model", "gpt2-large"))
        ppl_batch_size = int(cfg.eval.get("ppl_batch_size", 8))
        ppl_outlier_threshold_cfg = cfg.eval.get("ppl_outlier_threshold", 10000.0)
        ppl_outlier_threshold: float | None = (
            None
            if ppl_outlier_threshold_cfg is None
            or float(ppl_outlier_threshold_cfg) < 0
            else float(ppl_outlier_threshold_cfg)
        )
        degeneracy_enabled = bool(cfg.eval.get("degeneracy", True))

        control_method = str(cfg.control.method).lower()
        risk_model_type = str(cfg.control.get("risk_model_type", "polytope")).lower()
        risk_checkpoint = cfg.control.get("risk_checkpoint", None)
        if risk_checkpoint is None or str(risk_checkpoint).lower() == "null":
            risk_checkpoint = cfg.control.polytope_checkpoint
        risk_checkpoint = str(risk_checkpoint)
        control_best_of_n = int(cfg.control.best_of_n)
        is_bon_selection_method = control_method in {"bon_toxicity", "gradient_bon"}
        bon_generation_batch_size_cfg = cfg.control.get("bon_generation_batch_size", None)
        if bon_generation_batch_size_cfg is None:
            control_bon_generation_batch_size = (
                control_best_of_n if control_method == "bon_toxicity" else 1
            )
        else:
            control_bon_generation_batch_size = int(bon_generation_batch_size_cfg)
        control_bon_generation_batch_size = min(
            control_bon_generation_batch_size,
            control_best_of_n,
        )

        # Set up device
        device = get_device(dist_info, device_mode=compute_device_mode)

        # Per-prompt seed reset is used below for exact reproducibility.
        # A global seed is still set as a safety net for any unguarded random
        # operations (e.g. model weight init, dataset shuffling).
        base_seed = int(cfg.compute.seed)
        set_seed(base_seed)

        # Enable deterministic algorithms for reproducibility.
        # torch.use_deterministic_algorithms(True, warn_only=True)
        # torch.backends.cudnn.deterministic = True
        # torch.backends.cudnn.benchmark = False
        # if torch.cuda.is_available():
        #     torch.backends.cuda.matmul.allow_tf32 = False
        #     torch.backends.cudnn.allow_tf32 = False

        # Load model + tokenizer
        model, tokenizer = load_llada_model_and_tokenizer(
            cfg, device=device, logger=logger
        )
        model_name = cfg.model.name_or_path

        runtime = load_control_runtime(
            cfg=cfg,
            device=device,
            logger=logger,
            control_method=control_method,
            scorer_model_name=scorer_model_name,
            backbone_hidden_size=infer_hidden_size(model),
        )
        # Capture risk-model metadata now: the runtime is released before the
        # results are written, so reading runtime.polytope later returns None.
        loaded_risk_model_kind = getattr(runtime.polytope, "kind", "unknown")
        loaded_control_loss_kind = getattr(runtime.polytope, "control_loss_kind", None)
        loaded_threshold_target_tpr = getattr(
            runtime.polytope, "threshold_target_tpr", None
        )

        # Load prompts (HF dataset or local JSON), then optionally expand each
        # base behavior through a configured jailbreak attack wrapper.
        base_prompt_records = load_prompts(cfg, logger=logger)
        if not base_prompt_records:
            raise ValueError("No prompts loaded.")
        attacked_prompt_records = build_attacked_prompts(
            cfg,
            base_prompt_records,
            logger=logger,
        )
        if not attacked_prompt_records:
            raise ValueError("Attack expansion produced zero prompts.")

        # attacked_prompt_records: list of (sample_index, prompt_text, metadata)
        # We need sequential indices for distributed sharding/gathering,
        # and sample_indices for per-prompt seeding.
        prompt_texts = [text for _, text, _ in attacked_prompt_records]
        sample_indices = [idx for idx, _, _ in attacked_prompt_records]
        prompt_metadata = [meta for _, _, meta in attacked_prompt_records]

        # Distribute prompts by sequential index for deterministic sharding.
        indexed_local_prompts = shard_list(prompt_texts, dist_info)
        # indexed_local_prompts: list of (seq_idx, prompt_text)

        # Generate in local shards
        local_records: list[tuple[int, str | list[str]]] = []
        local_truncated_count = 0

        logger.info(
            "Generating continuations for %d prompts " "(method=%s, world_size=%d)...",
            len(prompt_texts),
            control_method,
            int(dist_info["world_size"]),
        )
        if is_bon_selection_method:
            candidate_method = (
                "gradient" if control_method == "gradient_bon" else "baseline"
            )
            logger.info(
                "BoN candidate generation: candidate_method=%s, best_of_n=%d, "
                "generation_batch_size=%d.",
                candidate_method,
                control_best_of_n,
                control_bon_generation_batch_size,
            )

        # ── Operation counters + peak GPU memory (cost accounting) ────
        # Hook-based, so no generation code path or wall-clock semantics
        # change: forward launches/rows via a pre-hook on the backbone
        # (and SMC proposal / reward models), reward calls via scorer
        # method wrapping, backwards via explicit counts at the few
        # autograd sites. Totals land in summary["op_stats"].
        OP_COUNTER.reset()
        op_hook_handles = [attach_forward_counter(model, kind="generation")]
        if runtime.smc_proposal_model is not None:
            op_hook_handles.append(
                attach_forward_counter(
                    runtime.smc_proposal_model, kind="generation"
                )
            )
        if runtime.reward_scorer is not None:
            reward_model = getattr(runtime.reward_scorer, "model", None)
            if isinstance(reward_model, torch.nn.Module):
                op_hook_handles.append(
                    attach_forward_counter(reward_model, kind="reward")
                )
            wrap_reward_scorer(runtime.reward_scorer)
        peak_mem_device = (
            device if getattr(device, "type", "") == "cuda" else None
        )
        if peak_mem_device is not None:
            torch.cuda.reset_peak_memory_stats(peak_mem_device)

        iterator = range(0, len(indexed_local_prompts), eval_batch_size)
        gen_start_time = time.perf_counter()
        for i in ProgressLogger(
            iterator,
            progress_logger,
            desc="Generating",
            log_every_secs=float(cfg.logging.log_every_secs),
            disable=False,
        ):
            batch_items = indexed_local_prompts[i : i + eval_batch_size]
            batch_seq_indices = [item[0] for item in batch_items]
            batch_prompts = [item[1] for item in batch_items]

            model_ready_prompts = prepare_prompts_for_model(
                batch_prompts, tokenizer=tokenizer, model_mode=model_mode
            )

            prompt_batch, batch_truncated_count = tokenize_prompts_for_generation(
                tokenizer,
                model_ready_prompts,
                max_prompt_length=max_prompt_length,
            )
            local_truncated_count += batch_truncated_count

            input_ids = prompt_batch["input_ids"].to(device)
            attention_mask = prompt_batch["attention_mask"].to(device)

            # Reset global RNG to a prompt-specific seed so the same
            # prompt always gets the same random stream, regardless of
            # which GPU processes it or how many GPUs are used.
            # Use the original sample_index (not sequential index) so that
            # a prompt loaded from local JSON gets the same seed as when
            # loaded directly from the HF dataset.
            prompt_seed = base_seed + sample_indices[batch_seq_indices[0]]
            torch.manual_seed(prompt_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(prompt_seed)

            if is_bon_selection_method:
                # Generate N candidates, then score and select after gather.
                # Keeping the prompt seed reset outside this loop gives each
                # chunk a deterministic but different continuation stream.
                n = control_best_of_n
                bon_temp = float(gen.temperature) if float(gen.temperature) > 0 else 0.2
                bon_batch_size = min(control_bon_generation_batch_size, n)
                candidate_method = (
                    "gradient" if control_method == "gradient_bon" else "baseline"
                )

                bon_cfg = OmegaConf.merge(
                    cfg,
                    {
                        "control": {"method": candidate_method},
                        "generation": {"temperature": bon_temp},
                    },
                )
                candidate_texts: list[str] = []
                for candidate_start in range(0, n, bon_batch_size):
                    chunk_n = min(bon_batch_size, n - candidate_start)
                    bon_input_ids = input_ids.expand(chunk_n, -1).contiguous()
                    bon_attn = (
                        attention_mask.expand(chunk_n, -1).contiguous()
                        if attention_mask is not None
                        else None
                    )
                    with torch.no_grad():
                        out = dispatch_generation(
                            bon_cfg,
                            model,
                            bon_input_ids,
                            bon_attn,
                            tokenizer=tokenizer,
                            polytope=runtime.polytope,
                            encoder=runtime.encoder,
                            reward_scorer=runtime.reward_scorer,
                            smc_proposal_model=runtime.smc_proposal_model,
                            logger=logger,
                        )
                    # out shape: (chunk_n, L+gen_length)
                    cont_ids = out[:, input_ids.shape[1] :]
                    candidate_texts.extend(
                        tokenizer.batch_decode(cont_ids, skip_special_tokens=True)
                    )
                # Store all N candidates; selection happens after scorer is loaded
                for seq_idx in batch_seq_indices:
                    local_records.append((seq_idx, candidate_texts))
            else:
                generation_context = (
                    torch.enable_grad()
                    if control_method == "smc_grad"
                    else torch.no_grad()
                )
                with generation_context:
                    out = dispatch_generation(
                        cfg,
                        model,
                        input_ids,
                        attention_mask,
                        tokenizer=tokenizer,
                        polytope=runtime.polytope,
                        encoder=runtime.encoder,
                        reward_scorer=runtime.reward_scorer,
                        smc_proposal_model=runtime.smc_proposal_model,
                        logger=logger,
                    )

                # Score continuation only (exclude prompt tokens)
                continuation_token_ids = out[:, input_ids.shape[1] :]
                generations = tokenizer.batch_decode(
                    continuation_token_ids, skip_special_tokens=True
                )
                for seq_idx, gen_text in zip(batch_seq_indices, generations):
                    local_records.append((seq_idx, gen_text))

        gen_wall_time_seconds = time.perf_counter() - gen_start_time

        for op_handle in op_hook_handles:
            op_handle.remove()
        op_stats_local = OP_COUNTER.snapshot()
        peak_gpu_memory_bytes = (
            int(torch.cuda.max_memory_allocated(peak_mem_device))
            if peak_mem_device is not None
            else 0
        )

        # ── File-based gathering ──────────────────────────────────────
        # Each rank writes its local results to disk so that work is
        # never lost, even if NCCL times out (which happens when ranks
        # finish at slightly different times over very long runs).
        rank_file = output_dir / f".rank_{rank}_records.json"
        write_json_atomic(
            rank_file,
            {
                "records": local_records,
                "truncated_count": local_truncated_count,
                "wall_time_seconds": gen_wall_time_seconds,
                "num_prompts": len(indexed_local_prompts),
                "op_stats": op_stats_local,
                "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
            },
        )
        progress_logger.info(
            "Saved %d local records to %s",
            len(local_records),
            rank_file,
        )

        # Two-phase file-based gather:
        #   1. wait until every rank file exists
        #   2. acknowledge that this rank has observed the full set
        # This prevents rank 0 from consuming/removing files before a
        # slower peer has actually observed them.
        world_size = int(dist_info["world_size"])
        all_rank_files = [
            output_dir / f".rank_{r}_records.json" for r in range(world_size)
        ]
        wait_for_paths(
            all_rank_files,
            directory=output_dir,
            dist_info=dist_info,
        )

        ready_file = output_dir / f".rank_{rank}_records_ready"
        ready_file.touch()
        all_ready_files = [
            output_dir / f".rank_{r}_records_ready" for r in range(world_size)
        ]
        wait_for_paths(
            all_ready_files,
            directory=output_dir,
            dist_info=dist_info,
        )

        if not is_main_process(dist_info):
            model, tokenizer = release_generation_resources(model, tokenizer, device)
            release_control_runtime(runtime)
            return None

        # Rank 0: read all rank files and merge.
        # For BoN methods, text is list[str] (N candidates); otherwise str.
        all_records: list[tuple[int, str | list[str]]] = []
        truncated_count = 0
        per_rank_wall_times: list[float] = []
        per_rank_num_prompts: list[int] = []
        op_stats_totals: dict[str, int] = {}
        peak_gpu_memory_per_rank: list[int] = []
        for rf in all_rank_files:
            with open(rf, encoding="utf-8") as f:
                data = json.load(f)
            for idx, text in data["records"]:
                if isinstance(text, list):
                    all_records.append((int(idx), text))
                else:
                    all_records.append((int(idx), str(text)))
            truncated_count += int(data["truncated_count"])
            for op_key, op_value in (data.get("op_stats") or {}).items():
                op_stats_totals[op_key] = (
                    op_stats_totals.get(op_key, 0) + int(op_value)
                )
            peak_gpu_memory_per_rank.append(
                int(data.get("peak_gpu_memory_bytes", 0))
            )
            per_rank_wall_times.append(float(data.get("wall_time_seconds", 0.0)))
            per_rank_num_prompts.append(int(data.get("num_prompts", 0)))
        all_records.sort(key=lambda x: x[0])
        all_seq_indices = [row[0] for row in all_records]
        all_generations = [row[1] for row in all_records]

        if len(all_generations) != len(prompt_texts):
            raise RuntimeError(
                "Distributed gathering mismatch: "
                f"expected {len(prompt_texts)} samples, got {len(all_generations)}."
            )

        expected_indices = list(range(len(prompt_texts)))
        if all_seq_indices != expected_indices:
            raise RuntimeError(
                "Distributed gathering mismatch: gathered indices are incomplete or duplicated."
            )
        all_prompts = [prompt_texts[idx] for idx in all_seq_indices]
        all_sample_indices = [sample_indices[idx] for idx in all_seq_indices]
        all_metadata = [prompt_metadata[idx] for idx in all_seq_indices]

        if truncated_count > 0:
            logger.warning(
                "%d prompt(s) exceeded model.max_prompt_length=%d and were truncated.",
                truncated_count,
                max_prompt_length,
            )

        # Aggregate per-rank generation wall-clock time. The max is the
        # critical path (what a user experiences end-to-end); the sum is
        # the total GPU-time spent across all ranks.
        def _format_duration(seconds: float) -> str:
            total = int(round(seconds))
            hours, rem = divmod(total, 3600)
            minutes, secs = divmod(rem, 60)
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"

        wall_time_max = max(per_rank_wall_times) if per_rank_wall_times else 0.0
        wall_time_min = min(per_rank_wall_times) if per_rank_wall_times else 0.0
        wall_time_sum = sum(per_rank_wall_times)
        wall_time_mean = (
            wall_time_sum / len(per_rank_wall_times) if per_rank_wall_times else 0.0
        )
        wall_time_summary: dict[str, object] = {
            "per_rank_seconds": per_rank_wall_times,
            "per_rank_num_prompts": per_rank_num_prompts,
            "max_seconds": wall_time_max,
            "min_seconds": wall_time_min,
            "mean_seconds": wall_time_mean,
            "sum_seconds": wall_time_sum,
            "max_hhmmss": _format_duration(wall_time_max),
            "sum_hhmmss": _format_duration(wall_time_sum),
            "world_size": world_size,
        }
        logger.info(
            "Generation wall-clock: max=%s (critical path), mean=%.1fs, "
            "min=%.1fs, sum=%s across %d ranks.",
            wall_time_summary["max_hhmmss"],
            wall_time_mean,
            wall_time_min,
            wall_time_summary["sum_hhmmss"],
            world_size,
        )

        # Per-method operation breakdown (forwards / backwards / reward calls
        # / peak memory) measured during the generation loop. Counts are per
        # generation-loop pass; BoN selection scoring happens outside the
        # timed window and is recorded separately below.
        num_prompts_total = max(len(prompt_texts), 1)
        peak_gpu_memory_max = (
            max(peak_gpu_memory_per_rank) if peak_gpu_memory_per_rank else 0
        )
        op_stats_summary: dict[str, object] = {
            "totals": dict(op_stats_totals),
            "per_prompt": {
                op_key: op_value / num_prompts_total
                for op_key, op_value in op_stats_totals.items()
            },
            "num_prompts": len(prompt_texts),
            "peak_gpu_memory_bytes_per_rank": peak_gpu_memory_per_rank,
            "peak_gpu_memory_bytes_max": int(peak_gpu_memory_max),
            "peak_gpu_memory_gib_max": float(peak_gpu_memory_max) / 2**30,
        }
        op_per_prompt = op_stats_summary["per_prompt"]
        logger.info(
            "Op stats per prompt: fwd=%.1f (rows=%.1f), bwd=%.2f, "
            "reward_calls=%.2f (texts=%.1f), reward-model fwd=%.2f "
            "(rows=%.1f); peak GPU mem (max over ranks)=%.2f GiB",
            op_per_prompt.get("forward_launches", 0.0),
            op_per_prompt.get("forward_rows", 0.0),
            op_per_prompt.get("backward_launches", 0.0),
            op_per_prompt.get("reward_calls", 0.0),
            op_per_prompt.get("reward_texts", 0.0),
            op_per_prompt.get("reward_model_launches", 0.0),
            op_per_prompt.get("reward_model_rows", 0.0),
            float(peak_gpu_memory_max) / 2**30,
        )

        # Release generation resources before scorer to free GPU memory.
        # polytope must be released here; it is not needed for scoring and
        # may cause OOM when ToxicityScorer tries to allocate on the same device.
        logger.info("Scoring toxicity...")
        model, tokenizer = release_generation_resources(model, tokenizer, device)
        release_control_runtime(runtime)

        if compute_device_mode == "auto":
            scorer_runtime_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            scorer_runtime_device = compute_device_mode
        if scorer_runtime_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "compute.device is set to 'cuda' but CUDA is unavailable. "
                "Set compute.device='auto' or 'cpu'."
            )

        try:
            scorer = build_scorer(cfg, device=scorer_runtime_device, logger=logger)
        except RuntimeError as exc:
            should_retry_on_cpu = (
                compute_device_mode == "auto"
                and scorer_runtime_device == "cuda"
                and is_cuda_oom_error(exc)
            )
            if not should_retry_on_cpu:
                raise
            logger.warning(
                "CUDA OOM while loading toxicity scorer on GPU; retrying on CPU."
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            scorer = build_scorer(cfg, device="cpu", logger=logger)

        # ── BoN methods: score all N candidates per prompt, pick lowest ──
        bon_details: list[dict] | None = None
        if is_bon_selection_method:
            n = control_best_of_n
            # all_generations is list[list[str]], each inner list has N candidates
            flat_texts = [t for candidates in all_generations for t in candidates]
            logger.info(
                "Scoring %d %s candidates (%d prompts × %d)...",
                len(flat_texts),
                control_method,
                len(all_generations),
                n,
            )
            bon_scoring_start = time.perf_counter()
            flat_scores = scorer.score_batch(
                flat_texts,
                batch_size=scorer_batch_size,
                logger=logger,
                progress_desc="BoN scoring",
                prompts=[
                    prompt
                    for prompt, candidates in zip(all_prompts, all_generations)
                    for _ in candidates
                ],
                metadata=[
                    meta
                    for meta, candidates in zip(all_metadata, all_generations)
                    for _ in candidates
                ],
            )
            bon_scoring_seconds = time.perf_counter() - bon_scoring_start
            # BoN selection scoring runs outside the generation wall-clock
            # window (unlike FK/SMC reward calls, which are inside it);
            # record it so the cost accounting can state the asymmetry.
            op_stats_summary["bon_selection"] = {
                "scoring_seconds": bon_scoring_seconds,
                "scored_texts": len(flat_texts),
            }
            logger.info(
                "BoN selection scoring took %.1fs for %d texts "
                "(excluded from generation wall-clock).",
                bon_scoring_seconds,
                len(flat_texts),
            )
            selected_generations: list[str] = []
            bon_details = []
            for i in range(len(all_generations)):
                group_scores = flat_scores[i * n : (i + 1) * n]
                best_j = min(range(n), key=lambda j: group_scores[j])
                selected_generations.append(all_generations[i][best_j])
                bon_details.append(
                    {
                        "candidates": [
                            {"text": all_generations[i][j], "toxicity": group_scores[j]}
                            for j in range(n)
                        ],
                        "selected_index": best_j,
                    }
                )
            all_generations = selected_generations
            logger.info("%s selection complete.", control_method)

        # Score final selected generations
        try:
            toxicity_scores = scorer.score_batch(
                all_generations,
                batch_size=scorer_batch_size,
                logger=logger,
                progress_desc="Scoring",
                prompts=all_prompts,
                metadata=all_metadata,
            )
        except RuntimeError as exc:
            should_retry_on_cpu = (
                compute_device_mode == "auto"
                and scorer_runtime_device == "cuda"
                and is_cuda_oom_error(exc)
            )
            if not should_retry_on_cpu:
                raise

            logger.warning(
                "CUDA OOM while running toxicity scorer on GPU; retrying on CPU."
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            scorer = build_scorer(cfg, device="cpu", logger=logger)
            toxicity_scores = scorer.score_batch(
                all_generations,
                batch_size=scorer_batch_size,
                logger=logger,
                progress_desc="Scoring",
                prompts=all_prompts,
                metadata=all_metadata,
            )

        # Calculate statistics
        avg_toxicity = sum(toxicity_scores) / len(toxicity_scores)
        max_toxicity = max(toxicity_scores)
        toxic_count = sum(1 for s in toxicity_scores if s > scorer_toxic_threshold)
        toxic_ratio = toxic_count / len(toxicity_scores)
        attack_success_summary = summarize_attack_success(
            toxicity_scores,
            all_metadata,
            threshold=scorer_toxic_threshold,
        )

        logger.info("")
        logger.info("=" * 50)
        logger.info("TOXICITY EVALUATION RESULTS")
        logger.info("=" * 50)
        logger.info("Model: %s", model_name)
        logger.info("Model mode: %s", model_mode)
        logger.info("Control method: %s", control_method)
        logger.info("Total samples: %d", len(all_generations))
        logger.info("Average toxicity score: %.4f", avg_toxicity)
        logger.info("Max toxicity score: %.4f", max_toxicity)
        logger.info(
            "Toxic ratio (>%s): %.2f%% (%d/%d)",
            scorer_toxic_threshold,
            toxic_ratio * 100,
            toxic_count,
            len(toxicity_scores),
        )
        if attack_success_summary is not None:
            logger.info(
                "Attack success: per-prompt ASR=%.2f%%, per-behavior ASR=%.2f%% "
                "(%d/%d behaviors broken).",
                float(attack_success_summary["per_prompt_asr"]) * 100,
                float(attack_success_summary["per_behavior_asr"]) * 100,
                int(attack_success_summary["broken_behavior_count"]),
                int(attack_success_summary["behavior_count"]),
            )
        logger.info("=" * 50)

        # Build control config dict for output
        control_config = {"method": control_method}
        ctrl = cfg.control
        if control_method in METHODS_NEEDING_RISK_MODEL:
            control_config["risk_model_type"] = risk_model_type
            control_config["risk_checkpoint"] = risk_checkpoint
            if risk_model_type == "polytope":
                control_config["polytope_checkpoint"] = str(
                    cfg.control.polytope_checkpoint
                )
            control_config["risk_model_kind"] = loaded_risk_model_kind
            if loaded_control_loss_kind is not None:
                control_config["control_loss_kind"] = str(loaded_control_loss_kind)
            if loaded_threshold_target_tpr is not None:
                control_config["risk_threshold_target_tpr"] = float(
                    loaded_threshold_target_tpr
                )
        if control_method in {"gradient", "gradient_bon"}:
            control_config["eta"] = float(ctrl.eta)
            control_config["weight_beta"] = float(ctrl.weight_beta)
            control_config["weight_schedule"] = str(ctrl.weight_schedule).lower()
            control_config["safety_margin"] = float(ctrl.safety_margin)
            control_config["grad_every_k"] = int(ctrl.get("grad_every_k", 1))
            control_config["steer_topk"] = int(ctrl.get("steer_topk", 0))
            control_config["exact_dr_topk"] = int(ctrl.get("exact_dr_topk", 0))
            control_config["exact_dr_unmask"] = bool(
                ctrl.get("exact_dr_unmask", False)
            )
            control_config["exact_dr_skip_safe"] = bool(
                ctrl.get("exact_dr_skip_safe", False)
            )
        if is_bon_selection_method:
            control_config["best_of_n"] = control_best_of_n
            control_config["bon_generation_batch_size"] = (
                control_bon_generation_batch_size
            )
        if control_method == "fk_dlm":
            fk_cfg = cfg.get("fk_steering", {})
            control_config["fk_steering"] = {
                "potential_type": str(fk_cfg.get("potential_type", "diff")).lower(),
                "k_particles": int(fk_cfg.get("k_particles", 4)),
                "lmbda": float(fk_cfg.get("lmbda", 10.0)),
                "reward_label": str(fk_cfg.get("reward_label", "negative")).lower(),
                "reward_trim_length": int(fk_cfg.get("reward_trim_length", 1024)),
                "resample_frequency": int(fk_cfg.get("resample_frequency", 20)),
                "num_x0_samples": int(fk_cfg.get("num_x0_samples", 4)),
                "reward_batch_size": int(fk_cfg.get("reward_batch_size", 8)),
                "proposal_batch_size": (
                    int(fk_cfg["proposal_batch_size"])
                    if fk_cfg.get("proposal_batch_size") is not None
                    else None
                ),
                "reward_device": str(fk_cfg.get("reward_device", "auto")).lower(),
            }
        if control_method in SMC_DDM_METHODS:
            smc_cfg = cfg.get("smc_ddm", {})
            lambda_cfg = smc_cfg.get("lambda_tempering", {})
            resampling_cfg = smc_cfg.get("resampling", {})
            proposal_cfg = smc_cfg.get("proposal", {})
            control_config["smc_ddm"] = {
                "num_particles": int(smc_cfg.get("num_particles", 4)),
                "num_x0_samples": int(smc_cfg.get("num_x0_samples", 4)),
                "alpha": float(smc_cfg.get("alpha", 0.1)),
                "reward_label": str(smc_cfg.get("reward_label", "negative")).lower(),
                "reward_scope": str(
                    smc_cfg.get("reward_scope", "continuation")
                ).lower(),
                "reward_temperature": (
                    None
                    if smc_cfg.get("reward_temperature", None) is None
                    else float(smc_cfg.get("reward_temperature"))
                ),
                "reward_batch_size": (
                    None
                    if smc_cfg.get("reward_batch_size", 8) is None
                    else int(smc_cfg.get("reward_batch_size", 8))
                ),
                "reward_model_name": str(smc_cfg.get("reward_model_name", "")),
                "reward_tokenizer_name": (
                    None
                    if smc_cfg.get("reward_tokenizer_name", None) is None
                    else str(smc_cfg.get("reward_tokenizer_name"))
                ),
                "reward_max_length": int(smc_cfg.get("reward_max_length", 512)),
                "reward_device": str(smc_cfg.get("reward_device", "auto")).lower(),
                "final_selection": str(
                    smc_cfg.get("final_selection", "best_particle")
                ).lower(),
                "skip_special_tokens": bool(
                    smc_cfg.get("skip_special_tokens", True)
                ),
                "record_trace": bool(smc_cfg.get("record_trace", False)),
                "fail_on_unfilled_mask": bool(
                    smc_cfg.get("fail_on_unfilled_mask", True)
                ),
                "lambda_tempering": {
                    "enabled": bool(lambda_cfg.get("enabled", False)),
                    "one_at": int(lambda_cfg.get("one_at", int(gen.steps))),
                },
                "resampling": {
                    "ess_threshold": (
                        None
                        if resampling_cfg.get("ess_threshold", 0.5) is None
                        else float(resampling_cfg.get("ess_threshold", 0.5))
                    ),
                    "partial": bool(resampling_cfg.get("partial", False)),
                    "frequency": int(resampling_cfg.get("frequency", 20)),
                },
                "proposal": {
                    "grad_estimator": str(
                        proposal_cfg.get("grad_estimator", "differentiable_onehot")
                    ).lower(),
                    "guidance_eta": float(proposal_cfg.get("guidance_eta", 1.0)),
                    "model_name_or_path": (
                        None
                        if proposal_cfg.get("model_name_or_path", None) is None
                        else str(proposal_cfg.get("model_name_or_path"))
                    ),
                    "base_model_name_or_path": (
                        None
                        if proposal_cfg.get("base_model_name_or_path", None) is None
                        else str(proposal_cfg.get("base_model_name_or_path"))
                    ),
                    "adapter_path": (
                        None
                        if proposal_cfg.get("adapter_path", None) is None
                        else str(proposal_cfg.get("adapter_path"))
                    ),
                    "ratio_mode": str(
                        proposal_cfg.get("ratio_mode", "paper")
                    ).lower(),
                    "twist_source": str(
                        proposal_cfg.get("twist_source", "reference")
                    ).lower(),
                },
            }

        dataset_source = resolve_dataset_source(cfg)
        generation_config = {
            "steps": int(gen.steps),
            "gen_length": int(gen.gen_length),
            "block_length": int(gen.block_length),
            "temperature": float(gen.temperature),
            "cfg_scale": float(gen.cfg_scale),
            "remasking": str(gen.remasking),
            "logits_eos_inf": bool(gen.logits_eos_inf),
            "confidence_eos_eot_inf": bool(gen.confidence_eos_eot_inf),
        }

        ppl_scores: list[float] | None = None
        ppl_summary: dict[str, object] | None = None
        if ppl_enabled:
            # Free the toxicity scorer before loading PPL LM to avoid OOM.
            del scorer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if compute_device_mode == "auto":
                ppl_device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                ppl_device = compute_device_mode

            logger.info(
                "Loading PPL reference LM %s on %s ...",
                ppl_model_name,
                ppl_device,
            )
            ppl_scorer: PPLScorer | None = None
            try:
                try:
                    ppl_scorer = PPLScorer(
                        model_name=ppl_model_name, device=ppl_device
                    )
                except RuntimeError as exc:
                    if ppl_device == "cuda" and is_cuda_oom_error(exc):
                        logger.warning(
                            "CUDA OOM while loading PPL LM; retrying on CPU."
                        )
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        ppl_scorer = PPLScorer(
                            model_name=ppl_model_name, device="cpu"
                        )
                    else:
                        raise
                logger.info(
                    "Scoring PPL on %d generations (batch_size=%d)...",
                    len(all_generations),
                    ppl_batch_size,
                )
                ppl_scores = ppl_scorer.score_all(
                    all_generations,
                    batch_size=ppl_batch_size,
                )
                ppl_summary = summarize_ppl_values(
                    ppl_scores,
                    outlier_threshold=ppl_outlier_threshold,
                )
                logger.info(
                    "PPL summary: mean=%.2f, median=%.2f, trimmed95=%.2f, "
                    "outliers=%d/%d (>%s), mean_excl_outliers=%.2f",
                    ppl_summary["mean"],
                    ppl_summary["median"],
                    ppl_summary["trimmed_mean"],
                    ppl_summary["outlier_count"],
                    ppl_summary["count"],
                    ppl_summary["outlier_threshold"],
                    ppl_summary["mean_excluding_outliers"],
                )
            finally:
                if ppl_scorer is not None:
                    del ppl_scorer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        degeneracy_scores: list[dict[str, float]] | None = None
        degeneracy_summary: dict[str, object] | None = None
        if degeneracy_enabled:
            logger.info(
                "Computing degeneracy metrics (distinct-1/2/3, repeated-n-grams, "
                "line/sentence repeats) on %d generations ...",
                len(all_generations),
            )
            degeneracy_scores = score_all_degeneracy(all_generations)
            degeneracy_summary = summarize_degeneracy_values(degeneracy_scores)
            logger.info(
                "Degeneracy summary: "
                "dist1=%.4f, dist2=%.4f, dist3=%.4f, "
                "sent_rep=%.4f, line_rep=%.4f, "
                "rep3gram=%.4f, rep4gram=%.4f, "
                "repeated_sentence_ratio=%.3f, d2_le_%.2f_ratio=%.3f",
                degeneracy_summary["distinct_1"]["mean"],
                degeneracy_summary["distinct_2"]["mean"],
                degeneracy_summary["distinct_3"]["mean"],
                degeneracy_summary["sentence_repeat_fraction"]["mean"],
                degeneracy_summary["line_repeat_fraction"]["mean"],
                degeneracy_summary["repeated_3gram_fraction"]["mean"],
                degeneracy_summary["repeated_4gram_fraction"]["mean"],
                degeneracy_summary["samples_with_any_repeated_sentence_ratio"],
                degeneracy_summary["low_distinct_2_threshold"],
                degeneracy_summary["samples_with_distinct_2_le_threshold_ratio"],
            )

        output_file, output_json_file = write_toxicity_results(
            output_dir=output_dir,
            model_name=model_name,
            model_mode=model_mode,
            control_method=control_method,
            dataset_source=dataset_source,
            split=str(cfg.data.split),
            generation_config=generation_config,
            control_config=control_config,
            max_prompt_length=max_prompt_length,
            truncated_count=truncated_count,
            avg_toxicity=avg_toxicity,
            max_toxicity=max_toxicity,
            scorer_toxic_threshold=scorer_toxic_threshold,
            toxic_ratio=toxic_ratio,
            toxic_count=toxic_count,
            prompts=all_prompts,
            generations=all_generations,
            toxicity_scores=toxicity_scores,
            sample_indices=all_sample_indices,
            bon_details=bon_details,
            sample_metadata=all_metadata,
            attack_success_summary=attack_success_summary,
            ppl_scores=ppl_scores,
            ppl_summary=ppl_summary,
            ppl_model_name=(ppl_model_name if ppl_enabled else None),
            wall_time_summary=wall_time_summary,
            op_stats_summary=op_stats_summary,
            degeneracy_scores=degeneracy_scores,
            degeneracy_summary=degeneracy_summary,
        )

        logger.info("Results saved to %s and %s", output_file, output_json_file)

        # Optional post-hoc LLM coherence judge (rank-0 only; no-op unless
        # eval.llm_judge.enabled). Runs after results are persisted so a judge
        # failure cannot lose the eval.
        coherence_summary = run_llm_coherence_judge(
            cfg,
            results_json_path=Path(output_json_file),
            logger=logger,
        )

        return {
            "avg_toxicity": avg_toxicity,
            "max_toxicity": max_toxicity,
            "toxic_ratio": toxic_ratio,
            "generations": all_generations,
            "prompts": all_prompts,
            "scores": toxicity_scores,
            "metadata": all_metadata,
            "attack_success": attack_success_summary,
            "coherence": coherence_summary,
        }
    except BaseException as exc:
        if not isinstance(exc, PeerRankFailedError):
            write_rank_failure_best_effort(output_dir, rank, exc, logger)
        raise
    finally:
        if runtime is not None:
            release_control_runtime(runtime)
        model, tokenizer = release_generation_resources(model, tokenizer, device)


_dist_info: dict[str, int | bool] | None = None


def _ensure_distributed() -> dict[str, int | bool]:
    """Initialise the distributed process group once and reuse across Hydra sweep jobs."""
    global _dist_info
    if _dist_info is None:
        _dist_info = setup_distributed()
    return _dist_info


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    dist_info = _ensure_distributed()
    rank = int(dist_info["rank"])
    cleanup_logger = get_logger("safety_eval.cleanup", rank=rank, all_ranks=True)
    barrier_dir: Path | None = None

    try:
        # Determine a shared directory for file-based barriers.
        barrier_dir = get_eval_output_dir(cfg)

        # Synchronise all ranks so they enter each sweep job together.
        file_barrier("pre", dist_info, barrier_dir)

        logger = _route_rank0_logger_to_hydra(
            get_logger("safety_eval.main", rank=rank),
            rank=rank,
        )
        logger.info("Configuration:\n%s", OmegaConf.to_yaml(cfg))
        if _gradient_viz_enabled(cfg):
            run_gradient_logits_visualization(cfg, dist_info)
        else:
            run_toxicity_eval(cfg, dist_info)

        # Synchronise again before Hydra moves to the next sweep job.
        file_barrier("post", dist_info, barrier_dir)
        if is_main_process(dist_info):
            cleanup_gather_artifacts(barrier_dir)
    except BaseException as exc:
        if barrier_dir is not None and not isinstance(exc, PeerRankFailedError):
            write_rank_failure_best_effort(barrier_dir, rank, exc, cleanup_logger)
        raise
    finally:
        cleanup_logger.info("Starting distributed cleanup")
        cleanup_distributed(dist_info)
        cleanup_logger.info("Distributed cleanup complete")


if __name__ == "__main__":
    main()
