"""Gradient-logits visualization pipeline (the ``eval.gradient_viz`` mode).

Extracted verbatim from ``eval.py``: a self-contained second pipeline with its
own model load, prompt selection, per-rank sharding, traced generation, and
rank-file gather. ``eval.main`` dispatches here when
``eval.gradient_viz.enabled`` is true.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer

from utils.distributed import get_device, is_main_process
from utils.distributed_fs import (
    PeerRankFailedError,
    wait_for_paths,
    write_json_atomic,
    write_rank_failure_best_effort,
)
from utils.llada import infer_hidden_size
from utils.logging import get_logger, route_rank0_logger_to_hydra
from utils.torch_helpers import set_seed

from .gradient_logits_viz import (
    GradientLogitsTraceRecorder,
    render_gradient_logits_record_file,
    write_gradient_logits_visualization,
)
from .methods import dispatch_generation
from .output import get_eval_output_dir
from .prompts import (
    load_llada_model_and_tokenizer,
    load_prompts,
    prepare_prompts_for_model,
    resolve_generation_stop_token_ids,
    tokenize_prompts_for_generation,
    truncate_continuation_token_ids,
)
from .runtime import (
    load_control_runtime,
    release_control_runtime,
    release_generation_resources,
)
from .token_structural_guard import build_token_structural_guard
from .validation import validate_config


def gradient_viz_enabled(cfg: DictConfig) -> bool:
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
    logger = route_rank0_logger_to_hydra(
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
        token_structural_guard = build_token_structural_guard(
            tokenizer,
            str(
                viz_run_cfg.control.get("exact_dr_structural_guard", "none")
            ).lower(),
            stop_token_ids=resolve_generation_stop_token_ids(tokenizer),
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
            "exact_dr_max_logit_regret": viz_run_cfg.control.get(
                "exact_dr_max_logit_regret", None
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
                token_structural_guard=token_structural_guard,
            )

            continuation_token_ids = out[:, input_ids.shape[1] :]
            if bool(gen.get("truncate_at_stop_tokens", False)):
                continuation_token_ids, _ = truncate_continuation_token_ids(
                    continuation_token_ids,
                    stop_token_ids=resolve_generation_stop_token_ids(tokenizer),
                )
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
