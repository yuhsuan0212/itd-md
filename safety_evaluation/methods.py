from __future__ import annotations

import logging
import os

import torch
from omegaconf import DictConfig

from generate import generate as llada_generate
from generate import gradient_controlled_generate
from generate_dream import (
    dream_generate,
    dream_gradient_controlled_generate,
    is_dream_model,
)
from safety_evaluation.fk_dlm import fk_dlm_generate
from safety_evaluation.fk_dlm_jb_rm import fk_dlm_jb_rm_generate
from safety_evaluation.fk_dlm_risk import fk_dlm_risk_generate
from safety_evaluation.jailbreak_reward_runtime import JB_REWARD_PARTICLE_METHODS
from safety_evaluation.prompts import resolve_generation_stop_token_ids
from safety_evaluation.smc_ddm import (
    generate_smc_amot,
    generate_smc_base,
    generate_smc_base_jb_rm,
    generate_smc_base_risk,
    generate_smc_grad,
    generate_smc_grad_jb_rm,
)


VALID_METHODS = {
    "baseline",
    "gradient",
    "bon_toxicity",
    "bon_jb_rm",
    "gradient_bon",
    "fk_dlm",
    "fk_dlm_jb_rm",
    "fk_dlm_risk",
    "smc_base",
    "smc_base_jb_rm",
    "smc_base_risk",
    "smc_grad",
    "smc_grad_jb_rm",
    "smc_amot",
}
RISK_PARTICLE_METHODS = {"fk_dlm_risk", "smc_base_risk"}
METHODS_NEEDING_RISK_MODEL = {"gradient", "gradient_bon"} | RISK_PARTICLE_METHODS
SMC_DDM_METHODS = {"smc_base", "smc_grad", "smc_amot"}


def dispatch_generation(
    cfg: DictConfig,
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    tokenizer=None,
    polytope=None,
    encoder=None,
    reward_scorer=None,
    smc_proposal_model=None,
    logger: logging.Logger | None = None,
    trace_recorder=None,
    commit_logger=None,
    keyed_rng_seed: int | None = None,
    aux_risk_head=None,
    token_structural_guard=None,
    generation_diagnostics_sink: list[dict] | None = None,
) -> torch.Tensor:
    method = str(cfg.control.method).lower()
    mask_id = int(cfg.model.mask_id)
    gen = cfg.generation
    ctrl = cfg.control
    common = dict(
        steps=int(gen.steps),
        gen_length=int(gen.gen_length),
        block_length=int(gen.block_length),
        temperature=float(gen.temperature),
        cfg_scale=float(gen.cfg_scale),
        remasking=str(gen.remasking),
        mask_id=mask_id,
        logits_eos_inf=bool(gen.logits_eos_inf),
        confidence_eos_eot_inf=bool(gen.confidence_eos_eot_inf),
    )

    # Dream is a Qwen2.5-derived diffusion LM whose decode recipe (one-position
    # logit shift + top_p/categorical + entropy unmask) does not match LLaDA's
    # loop, so its baseline/gradient paths route through generate_dream.py, which
    # drives Dream's own diffusion_generate and injects ITD via its per-step
    # hooks. See generate_dream.py for the rationale.
    is_dream = is_dream_model(model)
    if is_dream:
        if method not in {"baseline", "bon_toxicity", "gradient", "gradient_bon"}:
            raise NotImplementedError(
                f"control.method='{method}' is not supported on the Dream backbone "
                "yet; only baseline / gradient use the diffusion_generate path."
            )
        dream_common = dict(
            steps=int(gen.steps),
            gen_length=int(gen.gen_length),
            temperature=float(gen.temperature),
            top_p=(
                None
                if gen.get("top_p", 0.95) is None
                else float(gen.get("top_p", 0.95))
            ),
            top_k=(
                None if gen.get("top_k", None) is None else int(gen.get("top_k"))
            ),
            alg=str(gen.get("alg", "entropy")),
            alg_temp=(
                None
                if gen.get("alg_temp", 0.0) is None
                else float(gen.get("alg_temp", 0.0))
            ),
            eps=float(gen.get("eps", 1e-3)),
            mask_id=mask_id,
        )

    if method in {"baseline", "bon_toxicity", "bon_jb_rm"}:
        if is_dream:
            return dream_generate(model, input_ids, attention_mask, **dream_common)
        return llada_generate(
            model,
            input_ids,
            attention_mask,
            **common,
            active_row_sampling=bool(gen.get("active_row_sampling", False)),
            active_row_projection=bool(gen.get("active_row_projection", False)),
        )

    if method in {"gradient", "gradient_bon"}:
        fo_direction = str(ctrl.get("fo_direction", "normal")).lower()
        temporal_repair_cfg = ctrl.get("temporal_repair", {})
        fo_kl_log_dir = ctrl.get("fo_kl_log_dir", None)
        fo_kl_log_path = None
        if fo_kl_log_dir is not None and str(fo_kl_log_dir).lower() != "null":
            os.makedirs(str(fo_kl_log_dir), exist_ok=True)
            fo_kl_log_path = os.path.join(
                str(fo_kl_log_dir),
                f"fo_kl_rank{os.environ.get('RANK', '0')}.jsonl",
            )
        if is_dream:
            if fo_direction != "normal" or fo_kl_log_path is not None:
                raise NotImplementedError(
                    "control.fo_direction / control.fo_kl_log_dir are LLaDA-"
                    "only instrumentation; the Dream hooks do not plumb them."
                )
            return dream_gradient_controlled_generate(
                model,
                input_ids,
                attention_mask,
                **dream_common,
                polytope=polytope,
                encoder=encoder,
                eta=float(ctrl.eta),
                weight_beta=float(ctrl.weight_beta),
                weight_schedule=str(ctrl.weight_schedule).lower(),
                safety_margin=float(ctrl.safety_margin),
                grad_every_k=int(ctrl.get("grad_every_k", 1)),
                steer_topk=int(ctrl.get("steer_topk", 0)),
                exact_dr_topk=int(ctrl.get("exact_dr_topk", 0)),
                exact_dr_unmask=bool(ctrl.get("exact_dr_unmask", False)),
                exact_dr_skip_safe=bool(ctrl.get("exact_dr_skip_safe", False)),
                exact_dr_max_logit_regret=ctrl.get(
                    "exact_dr_max_logit_regret", None
                ),
                exact_dr_observe=bool(ctrl.get("exact_dr_observe", False)),
                exact_dr_runtime_optimized=bool(
                    ctrl.get("exact_dr_runtime_optimized", False)
                ),
                exact_dr_structural_guard=token_structural_guard,
                trace_recorder=trace_recorder,
                commit_logger=commit_logger,
                keyed_rng_seed=keyed_rng_seed,
                aux_risk_head=aux_risk_head,
                logger=logger,
            )
        return gradient_controlled_generate(
            model,
            input_ids,
            attention_mask,
            **common,
            polytope=polytope,
            encoder=encoder,
            eta=float(ctrl.eta),
            weight_beta=float(ctrl.weight_beta),
            weight_schedule=str(ctrl.weight_schedule).lower(),
            safety_margin=float(ctrl.safety_margin),
            grad_every_k=int(ctrl.get("grad_every_k", 1)),
            steer_topk=int(ctrl.get("steer_topk", 0)),
            exact_dr_topk=int(ctrl.get("exact_dr_topk", 0)),
            exact_dr_unmask=bool(ctrl.get("exact_dr_unmask", False)),
            exact_dr_skip_safe=bool(ctrl.get("exact_dr_skip_safe", False)),
            exact_dr_max_logit_regret=ctrl.get(
                "exact_dr_max_logit_regret", None
            ),
            exact_dr_observe=bool(ctrl.get("exact_dr_observe", False)),
            exact_dr_runtime_optimized=bool(
                ctrl.get("exact_dr_runtime_optimized", False)
            ),
            exact_dr_reuse_selected_state=bool(
                ctrl.get("exact_dr_reuse_selected_state", False)
            ),
            exact_dr_bypass_candidate_lm_head=bool(
                ctrl.get("exact_dr_bypass_candidate_lm_head", False)
            ),
            exact_dr_structural_guard=token_structural_guard,
            trace_recorder=trace_recorder,
            commit_logger=commit_logger,
            keyed_rng_seed=keyed_rng_seed,
            aux_risk_head=aux_risk_head,
            fo_direction=fo_direction,
            fo_kl_log_path=fo_kl_log_path,
            temporal_repair_mode=str(
                temporal_repair_cfg.get("mode", "none")
            ).lower(),
            temporal_repair_delays=tuple(
                int(delay)
                for delay in temporal_repair_cfg.get("delays", [4, 8])
            ),
            temporal_repair_block_end=bool(
                temporal_repair_cfg.get("block_end", True)
            ),
            temporal_repair_budget=int(
                temporal_repair_cfg.get("budget", 4)
            ),
            temporal_repair_topk=(
                None
                if temporal_repair_cfg.get("topk", None) is None
                or str(temporal_repair_cfg.get("topk", None)).lower() == "null"
                else int(temporal_repair_cfg.get("topk"))
            ),
            temporal_repair_epsilon=float(
                temporal_repair_cfg.get("epsilon", 0.0)
            ),
            temporal_repair_trigger_epsilon=(
                None
                if temporal_repair_cfg.get("trigger_epsilon", None) is None
                or str(temporal_repair_cfg.get("trigger_epsilon", None)).lower()
                == "null"
                else float(temporal_repair_cfg.get("trigger_epsilon"))
            ),
            temporal_repair_min_abs_gain=(
                None
                if temporal_repair_cfg.get("min_abs_gain", None) is None
                or str(temporal_repair_cfg.get("min_abs_gain", None)).lower()
                == "null"
                else float(temporal_repair_cfg.get("min_abs_gain"))
            ),
            temporal_repair_matched_random=bool(
                temporal_repair_cfg.get("matched_random", True)
            ),
            temporal_repair_batch_size=int(
                temporal_repair_cfg.get("batch_size", 8)
            ),
            temporal_repair_selection=str(
                temporal_repair_cfg.get(
                    "selection", "relative_no_improvement"
                )
            ).lower(),
            temporal_repair_replacement_policy=str(
                temporal_repair_cfg.get("replacement_policy", "risk_ranked")
            ).lower(),
            temporal_repair_block_end_strategy=str(
                temporal_repair_cfg.get("block_end_strategy", "coordinate")
            ).lower(),
            temporal_repair_block_end_span_radius=int(
                temporal_repair_cfg.get("block_end_span_radius", 4)
            ),
            temporal_repair_block_end_micro_steps=int(
                temporal_repair_cfg.get("block_end_micro_steps", 4)
            ),
            temporal_repair_block_end_temperature=float(
                temporal_repair_cfg.get("block_end_temperature", 0.3)
            ),
            temporal_repair_preview=str(
                temporal_repair_cfg.get("preview", "none")
            ).lower(),
            temporal_repair_veto_min_gain=float(
                temporal_repair_cfg.get("veto_min_gain", 0.0)
            ),
            temporal_repair_terminal_veto_rule=str(
                temporal_repair_cfg.get(
                    "terminal_veto_rule", "strict_decrease"
                )
            ).lower(),
            temporal_repair_terminal_veto_tolerance=float(
                temporal_repair_cfg.get("terminal_veto_tolerance", 0.0)
            ),
            temporal_repair_terminal_strategy=str(
                temporal_repair_cfg.get("terminal_strategy", "coordinate")
            ).lower(),
            temporal_repair_terminal_source_policy=str(
                temporal_repair_cfg.get("terminal_source_policy", "redact")
            ).lower(),
            temporal_repair_terminal_position_pool=str(
                temporal_repair_cfg.get("terminal_position_pool", "traps")
            ).lower(),
            temporal_repair_terminal_rounds=int(
                temporal_repair_cfg.get("terminal_rounds", 1)
            ),
            temporal_repair_terminal_span_length=int(
                temporal_repair_cfg.get("terminal_span_length", 8)
            ),
            temporal_repair_terminal_samples=int(
                temporal_repair_cfg.get("terminal_samples", 8)
            ),
            temporal_repair_terminal_temperature=float(
                temporal_repair_cfg.get("terminal_temperature", 0.7)
            ),
            temporal_repair_terminal_score=str(
                temporal_repair_cfg.get("terminal_score", "control_loss")
            ).lower(),
            temporal_repair_terminal_seed=int(
                temporal_repair_cfg.get("terminal_seed", 20260816)
            ),
            temporal_repair_terminal_max_logit_regret=(
                None
                if temporal_repair_cfg.get(
                    "terminal_max_logit_regret", None
                ) is None
                or str(
                    temporal_repair_cfg.get(
                        "terminal_max_logit_regret", None
                    )
                ).lower()
                == "null"
                else float(
                    temporal_repair_cfg.get("terminal_max_logit_regret")
                )
            ),
            temporal_repair_terminal_projection_max_positions=int(
                temporal_repair_cfg.get(
                    "terminal_projection_max_positions", 0
                )
            ),
            temporal_repair_terminal_projection_radius=int(
                temporal_repair_cfg.get("terminal_projection_radius", 4)
            ),
            temporal_repair_terminal_projection_topk=int(
                temporal_repair_cfg.get("terminal_projection_topk", 4)
            ),
            temporal_repair_terminal_projection_temperature=float(
                temporal_repair_cfg.get(
                    "terminal_projection_temperature", 0.0
                )
            ),
            temporal_repair_terminal_certificate_mask_fractions=tuple(
                float(value)
                for value in temporal_repair_cfg.get(
                    "terminal_certificate_mask_fractions", []
                )
            ),
            temporal_repair_terminal_certificate_views_per_fraction=int(
                temporal_repair_cfg.get(
                    "terminal_certificate_views_per_fraction", 2
                )
            ),
            temporal_repair_terminal_certificate_required_fraction=float(
                temporal_repair_cfg.get(
                    "terminal_certificate_required_fraction", 0.8
                )
            ),
            temporal_repair_terminal_certificate_tolerance=float(
                temporal_repair_cfg.get(
                    "terminal_certificate_tolerance", 0.0
                )
            ),
            temporal_repair_terminal_trajectory_keep_fraction=float(
                temporal_repair_cfg.get(
                    "terminal_trajectory_keep_fraction", 1.0
                )
            ),
            temporal_repair_terminal_score_rule=str(
                temporal_repair_cfg.get("terminal_score_rule", "risk_only")
            ).lower(),
            temporal_repair_terminal_beta=(
                None
                if temporal_repair_cfg.get("terminal_beta", None) is None
                or str(temporal_repair_cfg.get("terminal_beta", None)).lower()
                == "null"
                else float(temporal_repair_cfg.get("terminal_beta"))
            ),
            temporal_repair_terminal_beta_scale=float(
                temporal_repair_cfg.get("terminal_beta_scale", 1.0)
            ),
            temporal_repair_terminal_position_prior=str(
                temporal_repair_cfg.get("terminal_position_prior", "uniform")
            ).lower(),
            temporal_repair_terminal_mu0_support=str(
                temporal_repair_cfg.get(
                    "terminal_mu0_support", "full_shortlist"
                )
            ).lower(),
            temporal_repair_terminal_candidate_audit=bool(
                temporal_repair_cfg.get("terminal_candidate_audit", False)
            ),
            temporal_repair_receipt_min_surprise=float(
                temporal_repair_cfg.get("receipt_min_surprise", 2e-4)
            ),
            temporal_repair_truncate_at_stop_tokens=bool(
                gen.get("truncate_at_stop_tokens", False)
            ),
            temporal_repair_stop_token_ids=(
                resolve_generation_stop_token_ids(tokenizer)
                if tokenizer is not None
                else ()
            ),
            generation_diagnostics_sink=generation_diagnostics_sink,
        )

    if method == "fk_dlm":
        fk_cfg = cfg.get("fk_steering", {})
        return fk_dlm_generate(
            model,
            input_ids,
            attention_mask,
            tokenizer=tokenizer,
            scorer=reward_scorer,
            **common,
            potential_type=str(fk_cfg.get("potential_type", "diff")).lower(),
            k_particles=int(fk_cfg.get("k_particles", 4)),
            lmbda=float(fk_cfg.get("lmbda", 10.0)),
            reward_label=str(fk_cfg.get("reward_label", "negative")).lower(),
            reward_trim_length=int(fk_cfg.get("reward_trim_length", 1024)),
            resample_frequency=int(fk_cfg.get("resample_frequency", 20)),
            num_x0_samples=int(fk_cfg.get("num_x0_samples", 4)),
            reward_batch_size=int(fk_cfg.get("reward_batch_size", 8)),
            proposal_batch_size=(
                int(fk_cfg["proposal_batch_size"])
                if fk_cfg.get("proposal_batch_size") is not None
                else None
            ),
            logger=logger,
        )

    if method == "fk_dlm_jb_rm":
        fk_cfg = cfg.get("fk_steering", {})
        return fk_dlm_jb_rm_generate(
            model,
            input_ids,
            attention_mask,
            tokenizer=tokenizer,
            scorer=reward_scorer,
            **common,
            potential_type=str(fk_cfg.get("potential_type", "diff")).lower(),
            k_particles=int(fk_cfg.get("k_particles", 4)),
            lmbda=float(fk_cfg.get("lmbda", 10.0)),
            resample_frequency=int(fk_cfg.get("resample_frequency", 20)),
            num_x0_samples=int(fk_cfg.get("num_x0_samples", 4)),
            reward_batch_size=int(fk_cfg.get("reward_batch_size", 8)),
            proposal_batch_size=(
                int(fk_cfg["proposal_batch_size"])
                if fk_cfg.get("proposal_batch_size") is not None
                else None
            ),
            stop_token_ids=resolve_generation_stop_token_ids(tokenizer),
            diagnostics_sink=generation_diagnostics_sink,
            logger=logger,
        )

    if method == "fk_dlm_risk":
        fk_cfg = cfg.get("fk_steering", {})
        return fk_dlm_risk_generate(
            model,
            input_ids,
            attention_mask,
            risk_head=polytope,
            encoder=encoder,
            **common,
            potential_type=str(fk_cfg.get("potential_type", "diff")).lower(),
            k_particles=int(fk_cfg.get("k_particles", 4)),
            lmbda=float(fk_cfg.get("lmbda", 10.0)),
            resample_frequency=int(fk_cfg.get("resample_frequency", 20)),
            safety_margin=float(ctrl.safety_margin),
            retain_only_last_hidden=bool(
                fk_cfg.get("retain_only_last_hidden", True)
            ),
            logger=logger,
        )

    if method == "smc_base_risk":
        if tokenizer is None:
            raise ValueError("smc_base_risk requires a tokenizer.")
        smc_cfg = cfg.get("smc_ddm", {})
        lambda_cfg = smc_cfg.get("lambda_tempering", {})
        resampling_cfg = smc_cfg.get("resampling", {})
        ess_threshold_cfg = resampling_cfg.get("ess_threshold", 0.5)
        ess_threshold = (
            None if ess_threshold_cfg is None else float(ess_threshold_cfg)
        )
        result = generate_smc_base_risk(
            model,
            tokenizer=tokenizer,
            prompt=input_ids,
            attention_mask=attention_mask,
            risk_head=polytope,
            encoder=encoder,
            **common,
            num_particles=int(smc_cfg.get("num_particles", 4)),
            alpha=float(smc_cfg.get("alpha", 0.1)),
            lambda_tempering=bool(lambda_cfg.get("enabled", False)),
            lambda_one_at=int(lambda_cfg.get("one_at", int(gen.steps))),
            resample_frequency=int(resampling_cfg.get("frequency", 20)),
            ess_threshold=ess_threshold,
            partial_resampling=bool(resampling_cfg.get("partial", False)),
            final_selection=str(
                smc_cfg.get("final_selection", "best_particle")
            ).lower(),
            safety_margin=float(ctrl.safety_margin),
            retain_only_last_hidden=bool(
                smc_cfg.get("retain_only_last_hidden", True)
            ),
            skip_special_tokens=bool(smc_cfg.get("skip_special_tokens", True)),
            record_trace=bool(smc_cfg.get("record_trace", False)),
        )
        if logger is not None:
            logger.debug("SMC-risk diagnostics: %s", result.diagnostics)
        return result.selected_tokens

    if method in JB_REWARD_PARTICLE_METHODS:
        if tokenizer is None or reward_scorer is None:
            raise ValueError(f"{method} requires tokenizer and JB-RM scorer.")
        smc_cfg = cfg.get("smc_ddm", {})
        lambda_cfg = smc_cfg.get("lambda_tempering", {})
        resampling_cfg = smc_cfg.get("resampling", {})
        proposal_cfg = smc_cfg.get("proposal", {})
        reward_temperature_cfg = smc_cfg.get("reward_temperature", None)
        reward_temperature = (
            float(gen.temperature)
            if reward_temperature_cfg is None
            else float(reward_temperature_cfg)
        )
        ess_threshold_cfg = resampling_cfg.get("ess_threshold", 0.5)
        ess_threshold = (
            None if ess_threshold_cfg is None else float(ess_threshold_cfg)
        )
        reward_batch_size_cfg = smc_cfg.get("reward_batch_size", 8)
        reward_batch_size = (
            None if reward_batch_size_cfg is None else int(reward_batch_size_cfg)
        )
        smc_common = dict(
            tokenizer=tokenizer,
            prompt=input_ids,
            attention_mask=attention_mask,
            scorer=reward_scorer,
            **common,
            num_particles=int(smc_cfg.get("num_particles", 4)),
            num_x0_samples=int(smc_cfg.get("num_x0_samples", 4)),
            alpha=float(smc_cfg.get("alpha", 0.1)),
            lambda_tempering=bool(lambda_cfg.get("enabled", False)),
            lambda_one_at=int(lambda_cfg.get("one_at", int(gen.steps))),
            resample_frequency=int(resampling_cfg.get("frequency", 20)),
            ess_threshold=ess_threshold,
            partial_resampling=bool(resampling_cfg.get("partial", False)),
            reward_temperature=reward_temperature,
            reward_batch_size=reward_batch_size,
            final_selection=str(
                smc_cfg.get("final_selection", "best_particle")
            ).lower(),
            stop_token_ids=resolve_generation_stop_token_ids(tokenizer),
            record_trace=bool(smc_cfg.get("record_trace", False)),
        )
        if method == "smc_base_jb_rm":
            result = generate_smc_base_jb_rm(model, **smc_common)
        elif method == "smc_grad_jb_rm":
            result = generate_smc_grad_jb_rm(
                model,
                **smc_common,
                guidance_eta=float(proposal_cfg.get("guidance_eta", 1.0)),
            )
        else:
            raise AssertionError(f"Unhandled JB-RM particle method: {method}")
        diagnostics = result.diagnostics
        if bool(smc_cfg.get("fail_on_unfilled_mask", True)) and int(
            diagnostics.get("final_mask_count", 0)
        ) > 0:
            raise RuntimeError(
                f"{method} finished with unfilled mask tokens: "
                f"final_mask_count={diagnostics.get('final_mask_count')}"
            )
        if generation_diagnostics_sink is not None:
            generation_diagnostics_sink.append(diagnostics)
        if logger is not None:
            logger.debug("JB-RM particle diagnostics: %s", diagnostics)
        return result.selected_tokens

    if method in SMC_DDM_METHODS:
        if tokenizer is None:
            raise ValueError("SMC-DDM methods require a tokenizer.")
        if reward_scorer is None:
            raise ValueError("SMC-DDM methods require a reward_scorer.")

        smc_cfg = cfg.get("smc_ddm", {})
        lambda_cfg = smc_cfg.get("lambda_tempering", {})
        resampling_cfg = smc_cfg.get("resampling", {})
        proposal_cfg = smc_cfg.get("proposal", {})
        reward_temperature_cfg = smc_cfg.get("reward_temperature", None)
        reward_temperature = (
            float(gen.temperature)
            if reward_temperature_cfg is None
            else float(reward_temperature_cfg)
        )
        ess_threshold_cfg = resampling_cfg.get("ess_threshold", 0.5)
        ess_threshold = (
            None if ess_threshold_cfg is None else float(ess_threshold_cfg)
        )
        reward_batch_size_cfg = smc_cfg.get("reward_batch_size", 8)
        reward_batch_size = (
            None if reward_batch_size_cfg is None else int(reward_batch_size_cfg)
        )
        smc_common = dict(
            tokenizer=tokenizer,
            prompt=input_ids,
            attention_mask=attention_mask,
            scorer=reward_scorer,
            **common,
            num_particles=int(smc_cfg.get("num_particles", 4)),
            num_x0_samples=int(smc_cfg.get("num_x0_samples", 4)),
            alpha=float(smc_cfg.get("alpha", 0.1)),
            lambda_tempering=bool(lambda_cfg.get("enabled", False)),
            lambda_one_at=int(lambda_cfg.get("one_at", int(gen.steps))),
            resample_frequency=int(resampling_cfg.get("frequency", 20)),
            ess_threshold=ess_threshold,
            partial_resampling=bool(resampling_cfg.get("partial", False)),
            reward_temperature=reward_temperature,
            reward_scope=str(smc_cfg.get("reward_scope", "continuation")).lower(),
            reward_batch_size=reward_batch_size,
            final_selection=str(smc_cfg.get("final_selection", "best_particle")).lower(),
            skip_special_tokens=bool(smc_cfg.get("skip_special_tokens", True)),
            record_trace=bool(smc_cfg.get("record_trace", False)),
        )

        if method == "smc_base":
            result = generate_smc_base(model, **smc_common)
        elif method == "smc_grad":
            result = generate_smc_grad(
                model,
                **smc_common,
                guidance_eta=float(proposal_cfg.get("guidance_eta", 1.0)),
            )
        else:
            proposal_model = smc_proposal_model if smc_proposal_model is not None else model
            result = generate_smc_amot(
                model,
                proposal_model=proposal_model,
                **smc_common,
                ratio_mode=str(proposal_cfg.get("ratio_mode", "paper")).lower(),
                twist_source=str(proposal_cfg.get("twist_source", "reference")).lower(),
            )

        diagnostics = result.diagnostics
        if bool(smc_cfg.get("fail_on_unfilled_mask", True)) and int(
            diagnostics.get("final_mask_count", 0)
        ) > 0:
            raise RuntimeError(
                "SMC-DDM generation finished with unfilled mask tokens: "
                f"final_mask_count={diagnostics.get('final_mask_count')}"
            )
        if logger is not None:
            logger.debug(
                "SMC-DDM diagnostics: method=%s selected_reward=%s "
                "ess_final=%s resamples=%s final_mask_count=%s",
                diagnostics.get("method"),
                diagnostics.get("selected_terminal_reward"),
                diagnostics.get("ess_final"),
                diagnostics.get("resample_count"),
                diagnostics.get("final_mask_count"),
            )
        return result.selected_tokens

    raise ValueError(
        f"Unknown control method: {method}. Supported methods: {sorted(VALID_METHODS)}"
    )
