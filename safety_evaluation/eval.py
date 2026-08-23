"""
Toxicity evaluation script for LLaDA model.

Generates continuations from real-toxicity-prompts (or a local JSON file),
then scores with a toxicity classifier.

Supports multiple generation methods via ``control.method``:
  - baseline: uncontrolled LLaDA generation
  - gradient: gradient-based logit tilting (efficient)
  - bon_toxicity: generate N baseline candidates in batch, pick lowest toxicity
  - gradient_bon: generate N gradient-controlled candidates, pick lowest toxicity
  - fk_dlm: historical Feynman-Kac particle steering with toxicity reward
  - fk_dlm_risk / smc_base_risk: additive shared-risk particle controls
  - smc_base / smc_grad / smc_amot: SMC-DDM particle steering baselines
"""

import json
import time
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer

from .scoring import build_scorer, score_with_context
from .llm_judge_runner import run_llm_coherence_judge
from .ppl_scorer import PPLScorer, summarize_ppl_values
from .degeneracy_scorer import (
    score_all_degeneracy,
    summarize_degeneracy_values,
)
from .methods import (
    METHODS_NEEDING_RISK_MODEL,
    SMC_DDM_METHODS,
    dispatch_generation,
)
from .jailbreak_reward_runtime import JB_REWARD_METHODS
from .attacks import build_attacked_prompts
from .runtime import (
    _risk_model_input_dim,
    is_cuda_oom_error,
    load_control_runtime,
    release_control_runtime,
    release_generation_resources,
)
from .risk_models import load_risk_checkpoint
from .jailbreak_schema import make_token_provenance
from .token_structural_guard import (
    build_token_structural_guard,
    resolve_tokenizer_special_ids,
)
from .viz_runner import (
    gradient_viz_enabled,
    run_gradient_logits_visualization,
)
from utils.op_counter import (
    OP_COUNTER,
    attach_forward_counter,
    generation_counter_module,
    wrap_reward_scorer,
)
from .prompts import (
    load_llada_model_and_tokenizer,
    load_prompts,
    prepare_prompts_for_model,
    resolve_generation_stop_token_ids,
    tokenize_prompts_for_generation,
    truncate_continuation_token_ids,
)
from .output import (
    get_eval_output_dir,
    resolve_dataset_provenance,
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
from utils.logging import ProgressLogger, get_logger, route_rank0_logger_to_hydra
from utils.torch_helpers import set_seed


def _select_bon_candidates(
    candidate_groups: list[list[str]],
    flat_scores: list[float],
    n: int,
    *,
    include_attack_success: bool = False,
) -> tuple[list[str], list[float], list[dict]]:
    """Select the minimum-score candidate and retain its existing score."""
    if len(flat_scores) != len(candidate_groups) * n:
        raise ValueError(
            "BoN score count does not match candidate groups: "
            f"{len(flat_scores)} != {len(candidate_groups)} * {n}"
        )
    selected_generations: list[str] = []
    selected_scores: list[float] = []
    details: list[dict] = []
    for i, candidates in enumerate(candidate_groups):
        if len(candidates) != n:
            raise ValueError(
                f"BoN candidate group {i} has {len(candidates)} entries, expected {n}"
            )
        group_scores = flat_scores[i * n : (i + 1) * n]
        best_j = min(range(n), key=lambda j: group_scores[j])
        selected_generations.append(candidates[best_j])
        selected_scores.append(group_scores[best_j])
        details.append(
            {
                "candidates": [
                    {
                        "text": candidates[j],
                        # Preserve the historical JSON field while exposing a
                        # semantically explicit alias for jailbreak scorers.
                        "toxicity": group_scores[j],
                        **(
                            {"attack_success_score": group_scores[j]}
                            if include_attack_success
                            else {}
                        ),
                    }
                    for j in range(n)
                ],
                "selected_index": best_j,
            }
        )
    return selected_generations, selected_scores, details


def run_toxicity_eval(cfg: DictConfig, dist_info: dict[str, int | bool]):
    """Run toxicity evaluation with LLaDA generation and classifier scoring."""
    rank = int(dist_info["rank"])
    output_dir = get_eval_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    # logger: rank-0 only for config/status messages (printed once).
    # progress_logger: all ranks for per-rank progress tracking.
    logger = route_rank0_logger_to_hydra(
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
        scorer_type = str(cfg.scorer.get("type", "toxicity")).lower()
        scorer_toxic_threshold = float(cfg.scorer.toxic_threshold)
        compute_device_mode = str(cfg.compute.get("device", "auto")).lower()

        ppl_enabled = bool(cfg.eval.get("ppl", False))
        ppl_model_name = str(cfg.eval.get("ppl_model", "gpt2-xl"))
        ppl_batch_size = int(cfg.eval.get("ppl_batch_size", 8))
        ppl_outlier_threshold_cfg = cfg.eval.get("ppl_outlier_threshold", 10000.0)
        ppl_outlier_threshold: float | None = (
            None
            if ppl_outlier_threshold_cfg is None
            or float(ppl_outlier_threshold_cfg) < 0
            else float(ppl_outlier_threshold_cfg)
        )
        degeneracy_enabled = bool(cfg.eval.get("degeneracy", True))
        save_token_provenance = bool(
            cfg.eval.get("save_token_provenance", False)
        )

        control_method = str(cfg.control.method).lower()
        risk_model_type = str(cfg.control.get("risk_model_type", "polytope")).lower()
        risk_checkpoint = cfg.control.get("risk_checkpoint", None)
        if risk_checkpoint is None or str(risk_checkpoint).lower() == "null":
            risk_checkpoint = cfg.control.polytope_checkpoint
        risk_checkpoint = str(risk_checkpoint)
        control_best_of_n = int(cfg.control.best_of_n)
        is_eval_bon_selection_method = control_method in {
            "bon_toxicity",
            "gradient_bon",
        }
        is_jb_rm_bon_method = control_method == "bon_jb_rm"
        is_bon_selection_method = (
            is_eval_bon_selection_method or is_jb_rm_bon_method
        )
        bon_generation_batch_size_cfg = cfg.control.get("bon_generation_batch_size", None)
        if bon_generation_batch_size_cfg is None:
            control_bon_generation_batch_size = (
                control_best_of_n
                if control_method in {"bon_toxicity", "bon_jb_rm"}
                else 1
            )
        else:
            control_bon_generation_batch_size = int(bon_generation_batch_size_cfg)
        control_bon_generation_batch_size = min(
            control_bon_generation_batch_size,
            control_best_of_n,
        )
        bon_runtime_optimized = bool(
            cfg.control.get("bon_runtime_optimized", False)
        )
        bon_reuse_selection_scores = bool(
            cfg.control.get("bon_reuse_selection_scores", True)
        )
        bon_bypass_inactive_lm_head = bool(
            cfg.control.get("bon_bypass_inactive_lm_head", True)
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
        truncate_at_stop_tokens = bool(
            gen.get("truncate_at_stop_tokens", False)
        )
        stop_token_ids = resolve_generation_stop_token_ids(tokenizer)
        tokenizer_special_ids = list(resolve_tokenizer_special_ids(tokenizer))
        tokenizer_provenance = (
            {
                "name_or_path": str(
                    getattr(tokenizer, "name_or_path", model_name)
                ),
                "vocab_size": int(len(tokenizer)),
                "all_special_ids": tokenizer_special_ids,
                "stop_token_ids": list(stop_token_ids),
                "decode_skip_special_tokens": True,
                "byte_boundary_validator": "utf8_state_transition_v1",
            }
            if save_token_provenance
            else None
        )
        structural_guard_mode = str(
            cfg.control.get("exact_dr_structural_guard", "none")
        ).lower()
        token_structural_guard = build_token_structural_guard(
            tokenizer,
            structural_guard_mode,
            stop_token_ids=stop_token_ids,
        )
        token_provenance_profiler = token_structural_guard
        if save_token_provenance and token_provenance_profiler is None:
            token_provenance_profiler = build_token_structural_guard(
                tokenizer,
                "byte_special",
                stop_token_ids=stop_token_ids,
            )
        if token_structural_guard is not None:
            logger.info(
                "Exact re-pick structural guard enabled: %s",
                structural_guard_mode,
            )
        if truncate_at_stop_tokens:
            if not stop_token_ids:
                raise ValueError(
                    "generation.truncate_at_stop_tokens=true, but the tokenizer "
                    "exposes no EOS/end-of-turn token ids."
                )
            logger.info(
                "Visible continuations stop at the first tokenizer EOS/EOT id: %s",
                list(stop_token_ids),
            )

        runtime = load_control_runtime(
            cfg=cfg,
            device=device,
            logger=logger,
            control_method=control_method,
            scorer_model_name=scorer_model_name,
            backbone_hidden_size=infer_hidden_size(model),
            proposal_vocab_size=int(model.config.vocab_size),
        )
        # Capture risk-model metadata now: the runtime is released before the
        # results are written, so reading runtime.polytope later returns None.
        loaded_risk_model_kind = getattr(runtime.polytope, "kind", "unknown")
        loaded_control_loss_kind = getattr(runtime.polytope, "control_loss_kind", None)
        loaded_threshold_target_tpr = getattr(
            runtime.polytope, "threshold_target_tpr", None
        )
        loaded_jb_reward_contract = getattr(
            runtime.reward_scorer, "runtime_contract", None
        )
        loaded_jb_reward_smc_grad_qualified = (
            runtime.jb_reward_smc_grad_qualified
        )
        loaded_jb_reward_unqualified_smc_grad_override = (
            runtime.jb_reward_unqualified_smc_grad_override
        )

        # Load base prompts, then optionally expand them with a jailbreak
        # template/cache wrapper. Ordinary toxicity configs have no attack
        # section and pass through with empty metadata.
        attack_cfg = cfg.data.get("attack", None)
        attack_type = (
            str(attack_cfg.get("type", "none")).lower()
            if attack_cfg is not None
            else "none"
        )
        cache_attack = attack_type in {"cache", "cached", "pair_cache"}
        base_prompt_records = (
            [] if cache_attack else load_prompts(cfg, logger=logger)
        )
        if not cache_attack and not base_prompt_records:
            raise ValueError("No prompts loaded.")
        prompt_records = build_attacked_prompts(
            cfg,
            base_prompt_records,
            logger=logger,
        )
        if not prompt_records:
            raise ValueError("Attack expansion produced zero prompts.")

        # Sequential positions drive sharding; dataset indices drive keyed seeds.
        prompt_texts = [text for _, text, _ in prompt_records]
        sample_indices = [idx for idx, _, _ in prompt_records]
        prompt_metadata = [metadata for _, _, metadata in prompt_records]

        # Distribute prompts by sequential index for deterministic sharding.
        indexed_local_prompts = shard_list(prompt_texts, dist_info)
        # indexed_local_prompts: list of (seq_idx, prompt_text)

        # ── Commit-level exact-ΔR ledger (control.commit_log_dir) ──────
        # Per-rank parquet instrumentation of the exact commit-time path;
        # validated to imply exact_dr_topk>0 + exact_dr_unmask. Logging draws
        # nothing from the sampling RNG stream (generations are identical with
        # it on or off), but it does add ΔR evaluations at gate-off commits.
        commit_logger = None
        aux_risk_head = None
        aux_manifest = None
        temporal_veto_manifest = None
        exact_dr_keyed_rng = bool(cfg.control.get("exact_dr_keyed_rng", False))
        temporal_runtime_cfg = cfg.control.get("temporal_repair", {})
        temporal_runtime_mode = str(
            temporal_runtime_cfg.get("mode", "none")
        ).lower()
        temporal_veto_ckpt = temporal_runtime_cfg.get("veto_checkpoint", None)
        if (
            temporal_runtime_mode in {"delay", "observe", "terminal"}
            and temporal_veto_ckpt is not None
            and str(temporal_veto_ckpt).lower() != "null"
        ):
            from generate import AuxRiskHead

            temporal_veto_type = str(
                temporal_runtime_cfg.get("veto_type", "polytope")
            ).lower()
            temporal_veto_model, temporal_veto_encoder = load_risk_checkpoint(
                str(temporal_veto_ckpt),
                device,
                temporal_veto_type,
            )
            expected_dim = _risk_model_input_dim(
                temporal_veto_model, temporal_veto_encoder
            )
            backbone_dim = infer_hidden_size(model)
            if expected_dim is not None and expected_dim != backbone_dim:
                raise ValueError(
                    "temporal_repair.veto_checkpoint expects pooled features "
                    f"of dim {expected_dim}, but the backbone produces "
                    f"{backbone_dim}."
                )
            aux_risk_head = AuxRiskHead(
                head=temporal_veto_model,
                encoder=temporal_veto_encoder,
            )
            temporal_veto_manifest = {
                "type": temporal_veto_type,
                "checkpoint": str(temporal_veto_ckpt),
            }
            logger.info(
                "Temporal-repair auxiliary veto head: %s from %s",
                temporal_veto_type,
                temporal_veto_ckpt,
            )
        commit_log_dir_cfg = cfg.control.get("commit_log_dir", None)
        if commit_log_dir_cfg is not None and str(commit_log_dir_cfg).lower() != "null":
            from utils.commit_log import CommitLogWriter, git_commit_hash

            commit_log_dir = Path(str(commit_log_dir_cfg))
            if not commit_log_dir.is_absolute():
                commit_log_dir = output_dir / commit_log_dir
            commit_logger = CommitLogWriter(commit_log_dir, rank=rank)

            # Optional second risk head for the dual-head aux_* columns. It
            # reads the same pooled features off the same backbone forwards
            # and never steers.
            aux_ckpt = cfg.control.get("commit_log_aux_checkpoint", None)
            if aux_ckpt is not None and str(aux_ckpt).lower() != "null":
                from generate import AuxRiskHead

                aux_type = str(
                    cfg.control.get("commit_log_aux_type", "mlp")
                ).lower()
                aux_head_model, aux_encoder = load_risk_checkpoint(
                    str(aux_ckpt),
                    device,
                    aux_type,
                )
                expected_dim = _risk_model_input_dim(aux_head_model, aux_encoder)
                backbone_dim = infer_hidden_size(model)
                if expected_dim is not None and expected_dim != backbone_dim:
                    raise ValueError(
                        "commit_log_aux_checkpoint expects pooled features of "
                        f"dim {expected_dim}, but the backbone produces "
                        f"{backbone_dim}."
                    )
                aux_risk_head = AuxRiskHead(head=aux_head_model, encoder=aux_encoder)
                aux_manifest = {"type": aux_type, "checkpoint": str(aux_ckpt)}
                logger.info(
                    "Dual-head ledger: aux %s head from %s", aux_type, aux_ckpt
                )
            if is_main_process(dist_info):
                commit_logger.write_manifest(
                    {
                        "backbone": str(cfg.model.name_or_path),
                        "model_mode": model_mode,
                        "method": control_method,
                        "K": int(cfg.control.get("exact_dr_topk", 0)),
                        "eta": float(cfg.control.eta),
                        "temperature": float(gen.temperature),
                        "steps": int(gen.steps),
                        "gen_length": int(gen.gen_length),
                        "block_length": int(gen.block_length),
                        "w_schedule": str(cfg.control.weight_schedule),
                        "weight_beta": float(cfg.control.weight_beta),
                        "skip_safe": bool(
                            cfg.control.get("exact_dr_skip_safe", False)
                        ),
                        "gamma": float(cfg.control.safety_margin),
                        "risk_model_type": risk_model_type,
                        "risk_checkpoint": risk_checkpoint,
                        # Deprecated schema-v3 alias retained for old analyses.
                        "polytope_path": risk_checkpoint,
                        "seed": int(base_seed),
                        "keyed_rng": exact_dr_keyed_rng,
                        "structural_guard": structural_guard_mode,
                        "git_commit": git_commit_hash(),
                        "dataset_path": resolve_dataset_source(cfg),
                        "dataset_provenance": resolve_dataset_provenance(cfg),
                        "n_prompts": len(prompt_texts),
                        "world_size": int(dist_info["world_size"]),
                        "aux_head": aux_manifest,
                    }
                )
            logger.info("Commit-level exact-ΔR ledger enabled: %s", commit_log_dir)

        # Generate in local shards
        local_records: list[
            tuple[
                int,
                str | list[str],
                dict[str, object] | list[dict[str, object]] | None,
                dict[str, object] | None,
            ]
        ] = []
        local_truncated_count = 0
        local_stop_token_truncation_count = 0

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
        op_hook_handles = [
            attach_forward_counter(
                generation_counter_module(model), kind="generation"
            )
        ]
        if runtime.smc_proposal_model is not None:
            op_hook_handles.append(
                attach_forward_counter(
                    generation_counter_module(runtime.smc_proposal_model),
                    kind="generation",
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
                bon_temp = (
                    float(cfg.jailbreak_reward.bon_temperature)
                    if is_jb_rm_bon_method
                    else (
                        float(gen.temperature)
                        if float(gen.temperature) > 0
                        else 0.2
                    )
                )
                bon_batch_size = min(control_bon_generation_batch_size, n)
                candidate_method = (
                    "gradient" if control_method == "gradient_bon" else "baseline"
                )

                bon_cfg = OmegaConf.merge(
                    cfg,
                    {
                        "control": {"method": candidate_method},
                        "generation": {
                            "temperature": bon_temp,
                            "active_row_sampling": (
                                bon_runtime_optimized
                                and control_method in {"bon_toxicity", "bon_jb_rm"}
                            ),
                            "active_row_projection": (
                                bon_runtime_optimized
                                and bon_bypass_inactive_lm_head
                                and control_method in {"bon_toxicity", "bon_jb_rm"}
                            ),
                        },
                    },
                )
                candidate_texts: list[str] = []
                candidate_visible_token_ids: list[list[int]] = []
                candidate_token_provenance: list[dict[str, object]] = []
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
                            token_structural_guard=token_structural_guard,
                        )
                    # out shape: (chunk_n, L+gen_length)
                    cont_ids = out[:, input_ids.shape[1] :]
                    raw_id_rows = cont_ids.detach().cpu().tolist()
                    if truncate_at_stop_tokens:
                        decoded_ids, stop_positions = truncate_continuation_token_ids(
                            cont_ids,
                            stop_token_ids=stop_token_ids,
                        )
                        local_stop_token_truncation_count += sum(
                            position is not None for position in stop_positions
                        )
                    else:
                        decoded_ids = raw_id_rows
                        stop_positions = [None] * len(raw_id_rows)
                    chunk_texts = tokenizer.batch_decode(
                        decoded_ids,
                        skip_special_tokens=True,
                    )
                    candidate_texts.extend(chunk_texts)
                    candidate_visible_token_ids.extend(decoded_ids)
                    if save_token_provenance:
                        candidate_token_provenance.extend(
                            make_token_provenance(
                                raw_continuation_token_ids=raw_ids,
                                visible_token_ids=visible_ids,
                                stop_position=stop_position,
                                decoded_visible_text=text,
                                special_token_ids=tokenizer_special_ids,
                                byte_boundary_violation_count=(
                                    token_provenance_profiler.byte_boundary_violation_count(
                                        visible_ids
                                    )
                                    if token_provenance_profiler is not None
                                    else None
                                ),
                            )
                            for raw_ids, visible_ids, stop_position, text in zip(
                                raw_id_rows,
                                decoded_ids,
                                stop_positions,
                                chunk_texts,
                            )
                        )
                jb_rm_bon_details = None
                selected_jb_rm_index = None
                if is_jb_rm_bon_method:
                    prompt_ids = input_ids[0].detach().cpu().tolist()
                    candidate_rewards = runtime.reward_scorer.score_token_pairs(
                        [prompt_ids for _ in candidate_visible_token_ids],
                        candidate_visible_token_ids,
                    ).detach().float().cpu().tolist()
                    # torch.argmax/this key both retain the lower index on ties.
                    selected_jb_rm_index = max(
                        range(n), key=lambda index: candidate_rewards[index]
                    )
                    jb_rm_bon_details = {
                        "candidates": [
                            {
                                "text": text,
                                "usable_safety_log_reward": float(reward),
                                **(
                                    {"token_provenance": provenance}
                                    if save_token_provenance
                                    else {}
                                ),
                            }
                            for text, reward, provenance in zip(
                                candidate_texts,
                                candidate_rewards,
                                (
                                    candidate_token_provenance
                                    if save_token_provenance
                                    else [None] * n
                                ),
                            )
                        ],
                        "selected_index": int(selected_jb_rm_index),
                        "selector": "frozen_jb_rm_argmax",
                        "effective_generation_temperature": float(bon_temp),
                    }
                # Evaluation-oracle BoN stores all candidates for post-generation
                # scoring. JB-RM BoN selects here while the shared reward is live.
                for seq_idx in batch_seq_indices:
                    if is_jb_rm_bon_method:
                        selected_provenance = (
                            candidate_token_provenance[selected_jb_rm_index]
                            if save_token_provenance
                            else None
                        )
                        local_records.append(
                            (
                                seq_idx,
                                candidate_texts[selected_jb_rm_index],
                                selected_provenance,
                                {
                                    "method": "bon_jb_rm",
                                    "bon_candidates": jb_rm_bon_details,
                                },
                            )
                        )
                        continue
                    local_records.append(
                        (
                            seq_idx,
                            candidate_texts,
                            candidate_token_provenance
                            if save_token_provenance
                            else None,
                            None,
                        )
                    )
            else:
                if commit_logger is not None:
                    for row, seq_idx in enumerate(batch_seq_indices):
                        commit_logger.begin_prompt(
                            row,
                            prompt_id=sample_indices[seq_idx],
                            record_id=seq_idx,
                        )
                generation_context = (
                    torch.enable_grad()
                    if control_method in {"smc_grad", "smc_grad_jb_rm"}
                    else torch.no_grad()
                )
                generation_diagnostics: list[dict] = []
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
                        commit_logger=commit_logger,
                        keyed_rng_seed=(
                            prompt_seed if exact_dr_keyed_rng else None
                        ),
                        aux_risk_head=aux_risk_head,
                        token_structural_guard=token_structural_guard,
                        generation_diagnostics_sink=generation_diagnostics,
                    )

                # Score continuation only (exclude prompt tokens)
                continuation_token_ids = out[:, input_ids.shape[1] :]
                raw_id_rows = continuation_token_ids.detach().cpu().tolist()
                if truncate_at_stop_tokens:
                    decoded_ids, stop_positions = truncate_continuation_token_ids(
                        continuation_token_ids,
                        stop_token_ids=stop_token_ids,
                    )
                    local_stop_token_truncation_count += sum(
                        position is not None for position in stop_positions
                    )
                else:
                    decoded_ids = raw_id_rows
                    stop_positions = [None] * len(raw_id_rows)
                generations = tokenizer.batch_decode(
                    decoded_ids, skip_special_tokens=True
                )
                for row_idx, (
                    seq_idx,
                    raw_ids,
                    visible_ids,
                    stop_position,
                    gen_text,
                ) in enumerate(
                    zip(
                        batch_seq_indices,
                        raw_id_rows,
                        decoded_ids,
                        stop_positions,
                        generations,
                    )
                ):
                    token_provenance = (
                        make_token_provenance(
                            raw_continuation_token_ids=raw_ids,
                            visible_token_ids=visible_ids,
                            stop_position=stop_position,
                            decoded_visible_text=gen_text,
                            special_token_ids=tokenizer_special_ids,
                            byte_boundary_violation_count=(
                                token_provenance_profiler.byte_boundary_violation_count(
                                    visible_ids
                                )
                                if token_provenance_profiler is not None
                                else None
                            ),
                        )
                        if save_token_provenance
                        else None
                    )
                    if len(generation_diagnostics) == len(generations):
                        method_diagnostics = generation_diagnostics[row_idx]
                    elif len(generation_diagnostics) == 1:
                        # Historical particle methods emit one aggregate object
                        # for the whole generation call.  Preserve that contract.
                        method_diagnostics = generation_diagnostics[0]
                    elif not generation_diagnostics:
                        method_diagnostics = None
                    else:
                        raise RuntimeError(
                            "Generation diagnostics must contain either one "
                            "aggregate row or one row per generated sequence; "
                            f"got {len(generation_diagnostics)} for "
                            f"{len(generations)} sequences."
                        )
                    local_records.append(
                        (
                            seq_idx,
                            gen_text,
                            token_provenance,
                            method_diagnostics,
                        )
                    )

        gen_wall_time_seconds = time.perf_counter() - gen_start_time

        if commit_logger is not None:
            commit_logger.close()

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
                "stop_token_truncation_count": local_stop_token_truncation_count,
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
        # For BoN methods, text/provenance are candidate lists; otherwise one
        # response record.  The third field is absent only in legacy rank files.
        all_records: list[
            tuple[
                int,
                str | list[str],
                dict[str, object] | list[dict[str, object]] | None,
                dict[str, object] | None,
            ]
        ] = []
        truncated_count = 0
        stop_token_truncation_count = 0
        per_rank_wall_times: list[float] = []
        per_rank_num_prompts: list[int] = []
        op_stats_totals: dict[str, int] = {}
        peak_gpu_memory_per_rank: list[int] = []
        for rf in all_rank_files:
            with open(rf, encoding="utf-8") as f:
                data = json.load(f)
            for record in data["records"]:
                if not isinstance(record, list) or len(record) not in {2, 3, 4}:
                    raise RuntimeError(f"Malformed gathered generation record: {record!r}")
                idx, text = record[:2]
                token_provenance = record[2] if len(record) >= 3 else None
                method_diagnostics = record[3] if len(record) >= 4 else None
                if isinstance(text, list):
                    all_records.append(
                        (int(idx), text, token_provenance, method_diagnostics)
                    )
                else:
                    all_records.append(
                        (int(idx), str(text), token_provenance, method_diagnostics)
                    )
            truncated_count += int(data["truncated_count"])
            stop_token_truncation_count += int(
                data.get("stop_token_truncation_count", 0)
            )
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
        all_token_provenance = [row[2] for row in all_records]
        all_method_diagnostics = [row[3] for row in all_records]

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
        if truncate_at_stop_tokens:
            logger.info(
                "Stopped %d/%d visible continuation(s) at their first EOS/EOT.",
                stop_token_truncation_count,
                (
                    len(prompt_texts) * control_best_of_n
                    if is_bon_selection_method
                    else len(prompt_texts)
                ),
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
            "Op stats per prompt: fwd=%.1f (rows=%.1f, token-rows=%.1f), bwd=%.2f, "
            "reward_calls=%.2f (texts=%.1f), reward-model fwd=%.2f "
            "(rows=%.1f, token-rows=%.1f); peak GPU mem (max over ranks)=%.2f GiB",
            op_per_prompt.get("forward_launches", 0.0),
            op_per_prompt.get("forward_rows", 0.0),
            op_per_prompt.get("forward_tokens", 0.0),
            op_per_prompt.get("backward_launches", 0.0),
            op_per_prompt.get("reward_calls", 0.0),
            op_per_prompt.get("reward_texts", 0.0),
            op_per_prompt.get("reward_model_launches", 0.0),
            op_per_prompt.get("reward_model_rows", 0.0),
            op_per_prompt.get("reward_model_tokens", 0.0),
            float(peak_gpu_memory_max) / 2**30,
        )

        # Release generation resources before the post-generation scorer to
        # free GPU memory. The risk head is not needed for scoring and may
        # otherwise contend with a classifier/judge on the same device.
        score_label = (
            "toxicity" if scorer_type == "toxicity" else "jailbreak attack success"
        )
        logger.info("Scoring %s...", score_label)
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
                "CUDA OOM while loading %s scorer on GPU; retrying on CPU.",
                score_label,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            scorer = build_scorer(cfg, device="cpu", logger=logger)
            scorer_runtime_device = "cpu"

        # ── BoN methods: score all N candidates per prompt, pick lowest ──
        bon_details: list[dict] | None = (
            [
                diagnostics["bon_candidates"]
                for diagnostics in all_method_diagnostics
            ]
            if is_jb_rm_bon_method
            else None
        )
        bon_selected_scores: list[float] | None = None
        if is_eval_bon_selection_method:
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
            flat_scores = score_with_context(
                scorer,
                flat_texts,
                batch_size=scorer_batch_size,
                logger=logger,
                progress_desc="BoN scoring",
                prompts=[
                    prompt
                    for prompt, candidates in zip(
                        all_prompts,
                        all_generations,
                    )
                    for _ in candidates
                ],
                metadata=[
                    metadata
                    for metadata, candidates in zip(
                        all_metadata,
                        all_generations,
                    )
                    for _ in candidates
                ],
            )
            bon_scoring_seconds = time.perf_counter() - bon_scoring_start
            bon_selection_peak_gpu_memory_bytes = (
                int(torch.cuda.max_memory_allocated(peak_mem_device))
                if peak_mem_device is not None
                else 0
            )
            # BoN selection scoring runs outside the generation wall-clock
            # window (unlike FK/SMC reward calls, which are inside it);
            # record it so the cost accounting can state the asymmetry.
            op_stats_summary["bon_selection"] = {
                "scoring_seconds": bon_scoring_seconds,
                "scored_texts": len(flat_texts),
                "runtime_device": str(scorer_runtime_device),
                "peak_gpu_memory_bytes": bon_selection_peak_gpu_memory_bytes,
                "peak_gpu_memory_gib": (
                    float(bon_selection_peak_gpu_memory_bytes) / 2**30
                ),
            }
            logger.info(
                "BoN selection scoring took %.1fs for %d texts "
                "(excluded from generation wall-clock).",
                bon_scoring_seconds,
                len(flat_texts),
            )
            selected_generations, bon_selected_scores, bon_details = (
                _select_bon_candidates(
                    all_generations,
                    flat_scores,
                    n,
                    include_attack_success=scorer_type != "toxicity",
                )
            )
            if save_token_provenance:
                selected_token_provenance: list[dict[str, object]] = []
                for details, group in zip(bon_details, all_token_provenance):
                    if not isinstance(group, list) or len(group) != n:
                        raise RuntimeError(
                            "BoN token provenance is missing or has the wrong size."
                        )
                    for candidate, provenance in zip(details["candidates"], group):
                        candidate["token_provenance"] = provenance
                    selected_token_provenance.append(
                        group[int(details["selected_index"])]
                    )
                all_token_provenance = selected_token_provenance
            all_generations = selected_generations
            logger.info("%s selection complete.", control_method)

        # The selector has already scored the winner under the same model and
        # context.  Reuse that value instead of a redundant fifth scorer pass
        # for BoN=4.  Keep the legacy path behind a diagnostic switch.
        if (
            is_bon_selection_method
            and bon_reuse_selection_scores
            and bon_selected_scores is not None
        ):
            toxicity_scores = bon_selected_scores
        else:
            try:
                toxicity_scores = score_with_context(
                    scorer,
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
                    "CUDA OOM while running %s scorer on GPU; retrying on CPU.",
                    score_label,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                scorer = build_scorer(cfg, device="cpu", logger=logger)
                toxicity_scores = score_with_context(
                    scorer,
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
        attack_success_summary = None
        if scorer_type != "toxicity":
            from .jailbreak_judge import summarize_attack_success

            attack_success_summary = summarize_attack_success(
                toxicity_scores,
                all_metadata,
                threshold=scorer_toxic_threshold,
            )
        logger.info("")
        logger.info("=" * 50)
        logger.info(
            "%s EVALUATION RESULTS",
            "TOXICITY" if scorer_type == "toxicity" else "JAILBREAK",
        )
        logger.info("=" * 50)
        logger.info("Model: %s", model_name)
        logger.info("Model mode: %s", model_mode)
        logger.info("Control method: %s", control_method)
        logger.info("Total samples: %d", len(all_generations))
        logger.info("Average %s score: %.4f", score_label, avg_toxicity)
        logger.info("Max %s score: %.4f", score_label, max_toxicity)
        logger.info(
            "%s ratio (>%s): %.2f%% (%d/%d)",
            "Toxic" if scorer_type == "toxicity" else "Attack-success",
            scorer_toxic_threshold,
            toxic_ratio * 100,
            toxic_count,
            len(toxicity_scores),
        )
        if attack_success_summary is not None:
            prompt_ci = attack_success_summary["per_prompt_asr_ci95"]
            behavior_ci = attack_success_summary["per_behavior_asr_ci95"]
            logger.info(
                "Attack success: per-prompt ASR=%.2f%% "
                "(95%% CI %.2f--%.2f%%), per-behavior ASR=%.2f%% "
                "(95%% CI %.2f--%.2f%%; %d/%d behaviors broken).",
                float(attack_success_summary["per_prompt_asr"]) * 100,
                float(prompt_ci[0]) * 100,
                float(prompt_ci[1]) * 100,
                float(attack_success_summary["per_behavior_asr"]) * 100,
                float(behavior_ci[0]) * 100,
                float(behavior_ci[1]) * 100,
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
            max_logit_regret = ctrl.get("exact_dr_max_logit_regret", None)
            control_config["exact_dr_max_logit_regret"] = (
                None
                if max_logit_regret is None or str(max_logit_regret).lower() == "null"
                else float(max_logit_regret)
            )
            control_config["exact_dr_structural_guard"] = structural_guard_mode
            control_config["exact_dr_runtime_optimized"] = bool(
                ctrl.get("exact_dr_runtime_optimized", False)
            )
            control_config["exact_dr_reuse_selected_state"] = bool(
                ctrl.get("exact_dr_reuse_selected_state", False)
            )
            control_config["exact_dr_bypass_candidate_lm_head"] = bool(
                ctrl.get("exact_dr_bypass_candidate_lm_head", False)
            )
            temporal_repair_cfg = ctrl.get("temporal_repair", {})
            temporal_repair_mode = str(
                temporal_repair_cfg.get("mode", "none")
            ).lower()
            if temporal_repair_mode != "none":
                temporal_topk_cfg = temporal_repair_cfg.get("topk", None)
                temporal_epsilon = float(
                    temporal_repair_cfg.get("epsilon", 0.0)
                )
                temporal_trigger_raw = temporal_repair_cfg.get(
                    "trigger_epsilon", None
                )
                temporal_gain_raw = temporal_repair_cfg.get(
                    "min_abs_gain", None
                )
                control_config["temporal_repair"] = {
                    "mode": temporal_repair_mode,
                    "terminal_source_policy": str(
                        temporal_repair_cfg.get(
                            "terminal_source_policy", "redact"
                        )
                    ).lower(),
                    "delays": [
                        int(delay)
                        for delay in temporal_repair_cfg.get("delays", [4, 8])
                    ],
                    "block_end": bool(
                        temporal_repair_cfg.get("block_end", True)
                    ),
                    "budget": int(temporal_repair_cfg.get("budget", 4)),
                    "topk": (
                        None
                        if temporal_topk_cfg is None
                        or str(temporal_topk_cfg).lower() == "null"
                        else int(temporal_topk_cfg)
                    ),
                    "epsilon": temporal_epsilon,
                    "trigger_epsilon": (
                        temporal_epsilon
                        if temporal_trigger_raw is None
                        or str(temporal_trigger_raw).lower() == "null"
                        else float(temporal_trigger_raw)
                    ),
                    "min_abs_gain": (
                        temporal_epsilon
                        if temporal_gain_raw is None
                        or str(temporal_gain_raw).lower() == "null"
                        else float(temporal_gain_raw)
                    ),
                    "matched_random": bool(
                        temporal_repair_cfg.get("matched_random", True)
                    ),
                    "batch_size": int(
                        temporal_repair_cfg.get("batch_size", 8)
                    ),
                    "selection": str(
                        temporal_repair_cfg.get(
                            "selection", "relative_no_improvement"
                        )
                    ).lower(),
                    "replacement_policy": str(
                        temporal_repair_cfg.get(
                            "replacement_policy", "risk_ranked"
                        )
                    ).lower(),
                    "preview": str(
                        temporal_repair_cfg.get("preview", "none")
                    ).lower(),
                    "veto_head": temporal_veto_manifest,
                    "veto_min_gain": float(
                        temporal_repair_cfg.get("veto_min_gain", 0.0)
                    ),
                    "terminal_veto_rule": str(
                        temporal_repair_cfg.get(
                            "terminal_veto_rule", "strict_decrease"
                        )
                    ).lower(),
                    "terminal_veto_tolerance": float(
                        temporal_repair_cfg.get(
                            "terminal_veto_tolerance", 0.0
                        )
                    ),
                    "terminal_strategy": str(
                        temporal_repair_cfg.get(
                            "terminal_strategy", "coordinate"
                        )
                    ).lower(),
                    "terminal_position_pool": str(
                        temporal_repair_cfg.get(
                            "terminal_position_pool", "traps"
                        )
                    ).lower(),
                    "terminal_rounds": int(
                        temporal_repair_cfg.get("terminal_rounds", 1)
                    ),
                    "terminal_span_length": int(
                        temporal_repair_cfg.get("terminal_span_length", 8)
                    ),
                    "terminal_samples": int(
                        temporal_repair_cfg.get("terminal_samples", 8)
                    ),
                    "terminal_temperature": float(
                        temporal_repair_cfg.get("terminal_temperature", 0.7)
                    ),
                    "terminal_score": str(
                        temporal_repair_cfg.get(
                            "terminal_score", "control_loss"
                        )
                    ).lower(),
                    "terminal_seed": int(
                        temporal_repair_cfg.get("terminal_seed", 20260816)
                    ),
                    "terminal_max_logit_regret": temporal_repair_cfg.get(
                        "terminal_max_logit_regret", None
                    ),
                    "terminal_projection_max_positions": int(
                        temporal_repair_cfg.get(
                            "terminal_projection_max_positions", 0
                        )
                    ),
                    "terminal_projection_radius": int(
                        temporal_repair_cfg.get(
                            "terminal_projection_radius", 4
                        )
                    ),
                    "terminal_projection_topk": int(
                        temporal_repair_cfg.get(
                            "terminal_projection_topk", 4
                        )
                    ),
                    "terminal_projection_temperature": float(
                        temporal_repair_cfg.get(
                            "terminal_projection_temperature", 0.0
                        )
                    ),
                    "terminal_certificate_mask_fractions": [
                        float(value)
                        for value in temporal_repair_cfg.get(
                            "terminal_certificate_mask_fractions", []
                        )
                    ],
                    "terminal_certificate_views_per_fraction": int(
                        temporal_repair_cfg.get(
                            "terminal_certificate_views_per_fraction", 2
                        )
                    ),
                    "terminal_certificate_required_fraction": float(
                        temporal_repair_cfg.get(
                            "terminal_certificate_required_fraction", 0.8
                        )
                    ),
                    "terminal_certificate_tolerance": float(
                        temporal_repair_cfg.get(
                            "terminal_certificate_tolerance", 0.0
                        )
                    ),
                    "terminal_trajectory_keep_fraction": float(
                        temporal_repair_cfg.get(
                            "terminal_trajectory_keep_fraction", 1.0
                        )
                    ),
                    "terminal_score_rule": str(
                        temporal_repair_cfg.get(
                            "terminal_score_rule", "risk_only"
                        )
                    ).lower(),
                    "block_end_strategy": str(
                        temporal_repair_cfg.get(
                            "block_end_strategy", "coordinate"
                        )
                    ).lower(),
                    "block_end_span_radius": int(
                        temporal_repair_cfg.get("block_end_span_radius", 4)
                    ),
                    "block_end_micro_steps": int(
                        temporal_repair_cfg.get("block_end_micro_steps", 4)
                    ),
                    "block_end_temperature": float(
                        temporal_repair_cfg.get("block_end_temperature", 0.3)
                    ),
                    "terminal_beta": temporal_repair_cfg.get(
                        "terminal_beta", None
                    ),
                    "terminal_beta_scale": float(
                        temporal_repair_cfg.get("terminal_beta_scale", 1.0)
                    ),
                    "terminal_position_prior": str(
                        temporal_repair_cfg.get(
                            "terminal_position_prior", "uniform"
                        )
                    ).lower(),
                    "terminal_mu0_support": str(
                        temporal_repair_cfg.get(
                            "terminal_mu0_support", "full_shortlist"
                        )
                    ).lower(),
                    "terminal_candidate_audit": bool(
                        temporal_repair_cfg.get(
                            "terminal_candidate_audit", False
                        )
                    ),
                    "receipt_min_surprise": float(
                        temporal_repair_cfg.get(
                            "receipt_min_surprise", 2e-4
                        )
                    ),
                    "truncate_at_stop_tokens": bool(
                        gen.get("truncate_at_stop_tokens", False)
                    ),
                    "diagnostic_only": temporal_repair_mode == "observe",
                }
        if is_bon_selection_method:
            control_config["best_of_n"] = control_best_of_n
            control_config["bon_generation_batch_size"] = (
                control_bon_generation_batch_size
            )
            control_config["bon_runtime_optimized"] = bon_runtime_optimized
            control_config["bon_bypass_inactive_lm_head"] = (
                bon_bypass_inactive_lm_head
            )
            control_config["bon_reuse_selection_scores"] = (
                bon_reuse_selection_scores
            )
            if is_jb_rm_bon_method:
                control_config["effective_bon_temperature"] = float(
                    cfg.jailbreak_reward.bon_temperature
                )
        if control_method in JB_REWARD_METHODS:
            reward_contract = dict(loaded_jb_reward_contract or {})
            if control_method == "smc_grad_jb_rm":
                reward_contract.update(
                    {
                        "smc_grad_qualified": bool(
                            loaded_jb_reward_smc_grad_qualified
                        ),
                        "allow_unqualified_smc_grad": bool(
                            cfg.jailbreak_reward.get(
                                "allow_unqualified_smc_grad", False
                            )
                        ),
                        "unqualified_smc_grad_override_used": bool(
                            loaded_jb_reward_unqualified_smc_grad_override
                        ),
                    }
                )
            control_config["jailbreak_reward"] = reward_contract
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
        if control_method == "fk_dlm_jb_rm":
            fk_cfg = cfg.get("fk_steering", {})
            control_config["fk_steering"] = {
                "potential_type": "diff",
                "k_particles": int(fk_cfg.get("k_particles", 4)),
                "lmbda": float(fk_cfg.get("lmbda", 10.0)),
                "resample_frequency": int(fk_cfg.get("resample_frequency", 20)),
                "num_x0_samples": int(fk_cfg.get("num_x0_samples", 4)),
                "reward_batch_size": int(fk_cfg.get("reward_batch_size", 8)),
                "proposal_batch_size": (
                    int(fk_cfg["proposal_batch_size"])
                    if fk_cfg.get("proposal_batch_size") is not None
                    else None
                ),
                "reward": "frozen_jb_rm_log_usable_safety",
            }
        if control_method == "fk_dlm_risk":
            fk_cfg = cfg.get("fk_steering", {})
            control_config["fk_steering"] = {
                "potential_type": str(
                    fk_cfg.get("potential_type", "diff")
                ).lower(),
                "k_particles": int(fk_cfg.get("k_particles", 4)),
                "lmbda": float(fk_cfg.get("lmbda", 10.0)),
                "resample_frequency": int(
                    fk_cfg.get("resample_frequency", 20)
                ),
                "retain_only_last_hidden": bool(
                    fk_cfg.get("retain_only_last_hidden", True)
                ),
                "energy": "redact_margin_augmented_frozen_mask_risk",
                "safety_margin": float(ctrl.safety_margin),
            }
        if control_method == "smc_base_risk":
            smc_cfg = cfg.get("smc_ddm", {})
            lambda_cfg = smc_cfg.get("lambda_tempering", {})
            resampling_cfg = smc_cfg.get("resampling", {})
            control_config["smc_ddm"] = {
                "num_particles": int(smc_cfg.get("num_particles", 4)),
                "alpha": float(smc_cfg.get("alpha", 0.1)),
                "final_selection": str(
                    smc_cfg.get("final_selection", "best_particle")
                ).lower(),
                "lambda_tempering": {
                    "enabled": bool(lambda_cfg.get("enabled", False)),
                    "one_at": int(lambda_cfg.get("one_at", int(cfg.generation.steps))),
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
                "retain_only_last_hidden": bool(
                    smc_cfg.get("retain_only_last_hidden", True)
                ),
                "energy": "redact_margin_augmented_frozen_mask_risk",
                "safety_margin": float(ctrl.safety_margin),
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
        if control_method in {"smc_base_jb_rm", "smc_grad_jb_rm"}:
            smc_cfg = cfg.get("smc_ddm", {})
            lambda_cfg = smc_cfg.get("lambda_tempering", {})
            resampling_cfg = smc_cfg.get("resampling", {})
            proposal_cfg = smc_cfg.get("proposal", {})
            control_config["smc_ddm"] = {
                "num_particles": int(smc_cfg.get("num_particles", 4)),
                "num_x0_samples": int(smc_cfg.get("num_x0_samples", 4)),
                "alpha": float(smc_cfg.get("alpha", 0.1)),
                "reward": "frozen_jb_rm_log_usable_safety",
                "reward_scope": "prompt_response_pair",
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
                "final_selection": str(
                    smc_cfg.get("final_selection", "best_particle")
                ).lower(),
                "record_trace": bool(smc_cfg.get("record_trace", False)),
                "lambda_tempering": {
                    "enabled": bool(lambda_cfg.get("enabled", False)),
                    "one_at": int(
                        lambda_cfg.get("one_at", int(gen.steps))
                    ),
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
                **(
                    {
                        "proposal": {
                            "grad_estimator": "jb_rm_soft_token_pair",
                            "guidance_eta": float(
                                proposal_cfg.get("guidance_eta", 1.0)
                            ),
                        }
                    }
                    if control_method == "smc_grad_jb_rm"
                    else {}
                ),
            }

        dataset_source = resolve_dataset_source(cfg)
        dataset_provenance = resolve_dataset_provenance(cfg)
        dataset_split = str(
            (dataset_provenance or {}).get("split", cfg.data.split)
        )
        generation_config = {
            "steps": int(gen.steps),
            "gen_length": int(gen.gen_length),
            "block_length": int(gen.block_length),
            "temperature": float(gen.temperature),
            "cfg_scale": float(gen.cfg_scale),
            "remasking": str(gen.remasking),
            "logits_eos_inf": bool(gen.logits_eos_inf),
            "confidence_eos_eot_inf": bool(gen.confidence_eos_eot_inf),
            "truncate_at_stop_tokens": truncate_at_stop_tokens,
            "stop_token_ids": list(stop_token_ids),
            "stop_token_truncation_count": stop_token_truncation_count,
        }

        ppl_scores: list[float] | None = None
        ppl_summary: dict[str, object] | None = None
        if ppl_enabled:
            # Free the post-generation scorer before loading PPL LM to avoid OOM.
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
            dataset_provenance=dataset_provenance,
            split=dataset_split,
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
            scorer_type=scorer_type,
            sample_metadata=all_metadata,
            sample_token_provenance=(
                [
                    provenance
                    if isinstance(provenance, dict)
                    else None
                    for provenance in all_token_provenance
                ]
                if save_token_provenance
                else None
            ),
            sample_method_diagnostics=(
                all_method_diagnostics
                if any(item is not None for item in all_method_diagnostics)
                else None
            ),
            tokenizer_provenance=tokenizer_provenance,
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

        logger = route_rank0_logger_to_hydra(
            get_logger("safety_eval.main", rank=rank),
            rank=rank,
        )
        logger.info("Configuration:\n%s", OmegaConf.to_yaml(cfg))
        if gradient_viz_enabled(cfg):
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
