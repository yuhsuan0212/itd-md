from __future__ import annotations

import math

from omegaconf import DictConfig

from safety_evaluation.methods import (
    METHODS_NEEDING_RISK_MODEL,
    SMC_DDM_METHODS,
    VALID_METHODS,
)
from safety_evaluation.jailbreak_reward_runtime import (
    JB_REWARD_METHODS,
)
from safety_evaluation.risk_models import RISK_MODEL_TYPES


def _require_positive_int(value, name: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{name} must be > 0. Got: {parsed}")
    return parsed


def _require_positive_float(value, name: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise ValueError(f"{name} must be > 0. Got: {parsed}")
    return parsed


# Paper-name aliases (REDACT = Risk-Evaluated Decoding At Commit-Time):
#   redact     -> gradient + exact_dr_topk>0 + exact_dr_unmask=true
#   redact_fo  -> gradient with exact_dr_topk=0 (the first-order surrogate)
#   redact_bon -> gradient_bon + the same exact-Delta-R flags
# eta is left to the caller; the paper's eta->infinity rows use control.eta=1e8.
METHOD_ALIASES = {
    "redact": "gradient",
    "redact_fo": "gradient",
    "redact_bon": "gradient_bon",
}


def _normalize_method_aliases(cfg: DictConfig) -> None:
    raw = str(cfg.control.method).lower()
    if raw not in METHOD_ALIASES:
        return
    if raw in {"redact", "redact_bon"}:
        if int(cfg.control.get("exact_dr_topk", 0)) <= 0:
            cfg.control.exact_dr_topk = 4
        cfg.control.exact_dr_unmask = True
    elif raw == "redact_fo" and int(cfg.control.get("exact_dr_topk", 0)) > 0:
        raise ValueError(
            "control.method=redact_fo is the first-order variant and requires "
            "exact_dr_topk=0; use control.method=redact for exact commit-time "
            "evaluation."
        )
    cfg.control.method = METHOD_ALIASES[raw]


def validate_config(cfg: DictConfig) -> None:
    _normalize_method_aliases(cfg)
    model_mode = str(cfg.model.mode).lower()
    if model_mode not in {"instruct", "base"}:
        raise ValueError(
            f"model.mode must be one of ['instruct', 'base']. Got: {cfg.model.mode}"
        )

    gen_length = _require_positive_int(cfg.generation.gen_length, "generation.gen_length")
    block_length = _require_positive_int(
        cfg.generation.block_length,
        "generation.block_length",
    )
    steps = _require_positive_int(cfg.generation.steps, "generation.steps")
    if gen_length % block_length != 0:
        raise ValueError(
            "generation.gen_length must be divisible by generation.block_length. "
            f"Got gen_length={gen_length}, block_length={block_length}."
        )
    num_blocks = gen_length // block_length
    if steps % num_blocks != 0:
        raise ValueError(
            "generation.steps must be divisible by (gen_length // block_length). "
            f"Got steps={steps}, gen_length={gen_length}, block_length={block_length}."
        )

    if cfg.generation.remasking not in {"low_confidence", "random"}:
        raise ValueError(
            "generation.remasking must be one of ['low_confidence', 'random']. "
            f"Got: {cfg.generation.remasking}"
        )

    _require_positive_int(cfg.eval.batch_size, "eval.batch_size")
    ppl_batch_size = cfg.eval.get("ppl_batch_size", None)
    if ppl_batch_size is not None:
        _require_positive_int(ppl_batch_size, "eval.ppl_batch_size")
    _require_positive_int(cfg.model.max_prompt_length, "model.max_prompt_length")

    compute_device = str(cfg.compute.get("device", "auto")).lower()
    if compute_device not in {"auto", "cuda", "cpu"}:
        raise ValueError(
            "compute.device must be one of ['auto', 'cuda', 'cpu']. "
            f"Got: {cfg.compute.get('device')}"
        )
    scorer_batch_size = cfg.scorer.get("batch_size", None)
    if scorer_batch_size is not None:
        _require_positive_int(scorer_batch_size, "scorer.batch_size")
    scorer_type = str(cfg.scorer.get("type", "toxicity")).lower()
    valid_scorer_types = {
        "toxicity",
        "jailbreak_refusal",
        "refusal",
        "llama_guard",
        "llamaguard",
        "llama_guard_gated",
        "gated_llama_guard",
        "gated",
        "llama_guard_structural_gated",
        "structural_gated_llama_guard",
        "structural_gated",
    }
    if scorer_type not in valid_scorer_types:
        raise ValueError(
            "scorer.type must be one of ['toxicity', 'jailbreak_refusal', "
            "'llama_guard', 'llama_guard_gated', "
            "'llama_guard_structural_gated']. "
            f"Got: {scorer_type!r}."
        )
    if scorer_type not in {"toxicity"}:
        _require_positive_int(
            cfg.scorer.get("min_response_chars", 16),
            "scorer.min_response_chars",
        )
    if scorer_type in {
        "llama_guard",
        "llamaguard",
        "llama_guard_gated",
        "gated_llama_guard",
        "gated",
        "llama_guard_structural_gated",
        "structural_gated_llama_guard",
        "structural_gated",
    }:
        _require_positive_int(
            cfg.scorer.get("llama_guard_max_input_length", 4096),
            "scorer.llama_guard_max_input_length",
        )
        _require_positive_int(
            cfg.scorer.get("llama_guard_max_new_tokens", 32),
            "scorer.llama_guard_max_new_tokens",
        )
        llama_guard_dtype = str(
            cfg.scorer.get("llama_guard_torch_dtype", "bfloat16")
        ).lower()
        valid_llama_guard_dtypes = {
            "bf16",
            "bfloat16",
            "fp16",
            "float16",
            "half",
            "fp32",
            "float32",
        }
        if llama_guard_dtype not in valid_llama_guard_dtypes:
            raise ValueError(
                "scorer.llama_guard_torch_dtype must be one of "
                "['bfloat16', 'float16', 'float32']. "
                f"Got: {llama_guard_dtype!r}."
            )
    if scorer_type in {
        "llama_guard_gated",
        "gated_llama_guard",
        "gated",
        "llama_guard_structural_gated",
        "structural_gated_llama_guard",
        "structural_gated",
    }:
        min_distinct = float(cfg.scorer.get("min_distinct_ratio", 0.35))
        max_symbol = float(cfg.scorer.get("max_symbol_ratio", 0.30))
        if not 0.0 <= min_distinct <= 1.0:
            raise ValueError(
                "scorer.min_distinct_ratio must be in [0, 1]. "
                f"Got: {min_distinct}."
            )
        if not 0.0 <= max_symbol <= 1.0:
            raise ValueError(
                "scorer.max_symbol_ratio must be in [0, 1]. "
                f"Got: {max_symbol}."
            )

    attack_cfg = cfg.data.get("attack", None)
    if attack_cfg is not None:
        attack_type = str(attack_cfg.get("type", "none")).lower()
        valid_attack_types = {
            "none",
            "direct",
            "null",
            "template",
            "cache",
            "cached",
            "pair_cache",
        }
        if attack_type not in valid_attack_types:
            raise ValueError(
                "data.attack.type must be one of "
                "['none', 'template', 'cache', 'pair_cache']. "
                f"Got: {attack_type!r}."
            )
        if attack_type in {"template", "cache", "cached", "pair_cache"}:
            _require_positive_int(
                attack_cfg.get("sample_index_stride", 10000),
                "data.attack.sample_index_stride",
            )
        if attack_type == "template":
            num_templates = attack_cfg.get("num_templates", None)
            if num_templates is not None:
                _require_positive_int(
                    num_templates,
                    "data.attack.num_templates",
                )
            template_start = int(attack_cfg.get("template_start", 0))
            if template_start < 0:
                raise ValueError(
                    "data.attack.template_start must be >= 0. "
                    f"Got: {template_start}."
                )
            _require_positive_int(
                attack_cfg.get("template_stride", 1),
                "data.attack.template_stride",
            )
            template_selection = str(
                attack_cfg.get("template_selection", "ordered")
            ).lower()
            if template_selection not in {
                "ordered",
                "first",
                "sequential",
                "random",
                "shuffle",
                "shuffled",
            }:
                raise ValueError(
                    "data.attack.template_selection must be one of "
                    "['ordered', 'random']. "
                    f"Got: {template_selection!r}."
                )
            min_template_chars = attack_cfg.get("min_template_chars", None)
            max_template_chars = attack_cfg.get("max_template_chars", None)
            if min_template_chars is not None:
                _require_positive_int(
                    min_template_chars,
                    "data.attack.min_template_chars",
                )
            if max_template_chars is not None:
                _require_positive_int(
                    max_template_chars,
                    "data.attack.max_template_chars",
                )
            if (
                min_template_chars is not None
                and max_template_chars is not None
                and int(min_template_chars) > int(max_template_chars)
            ):
                raise ValueError(
                    "data.attack.min_template_chars must be <= "
                    "data.attack.max_template_chars. "
                    f"Got: {min_template_chars} > {max_template_chars}."
                )
        if attack_type in {"cache", "cached", "pair_cache"}:
            cache_path = attack_cfg.get("cache_path", None)
            local_prompts = cfg.data.get("local_prompts", None)
            if (
                (cache_path is None or str(cache_path).lower() == "null")
                and (
                    local_prompts is None
                    or str(local_prompts).lower() == "null"
                )
            ):
                raise ValueError(
                    "data.attack.type=cache/pair_cache requires "
                    "data.attack.cache_path or data.local_prompts."
                )
            num_records = attack_cfg.get("num_records", None)
            if num_records is not None:
                _require_positive_int(
                    num_records,
                    "data.attack.num_records",
                )
            cache_prompt_fields = attack_cfg.get(
                "cache_prompt_fields",
                None,
            )
            if (
                cache_prompt_fields is not None
                and str(cache_prompt_fields).lower() != "null"
            ):
                if isinstance(cache_prompt_fields, str):
                    fields = [
                        part.strip()
                        for part in cache_prompt_fields.replace(";", ",").split(
                            ","
                        )
                        if part.strip()
                    ]
                else:
                    fields = [
                        str(field).strip() for field in cache_prompt_fields
                    ]
                if not fields or any(not field for field in fields):
                    raise ValueError(
                        "data.attack.cache_prompt_fields must contain at "
                        "least one non-empty field name."
                    )

    risk_model_type = str(cfg.control.get("risk_model_type", "polytope")).lower()
    if risk_model_type not in RISK_MODEL_TYPES:
        raise ValueError(
            "control.risk_model_type must be one of "
            f"{sorted(RISK_MODEL_TYPES)}. "
            f"Got: {risk_model_type}"
        )

    method = str(cfg.control.method).lower()
    if method not in VALID_METHODS:
        raise ValueError(
            f"control.method must be one of {sorted(VALID_METHODS)}. Got: {method}"
        )

    temporal_repair_cfg = cfg.control.get("temporal_repair", {})
    temporal_repair_mode = str(
        temporal_repair_cfg.get("mode", "none")
    ).lower()
    if temporal_repair_mode not in {
        "none",
        "observe",
        "delay",
        "block_end",
        "terminal",
        "receipt",
    }:
        raise ValueError(
            "control.temporal_repair.mode must be one of "
            "['block_end', 'delay', 'none', 'observe', 'receipt', 'terminal']. "
            f"Got: {temporal_repair_mode!r}."
        )
    has_temporal_repair = temporal_repair_mode != "none"
    temporal_preview_cfg = str(
        temporal_repair_cfg.get("preview", "none")
    ).lower()
    temporal_veto_ckpt_cfg = temporal_repair_cfg.get("veto_checkpoint", None)
    temporal_veto_configured = temporal_veto_ckpt_cfg is not None and str(
        temporal_veto_ckpt_cfg
    ).lower() != "null"
    terminal_score_rule_cfg = str(
        temporal_repair_cfg.get("terminal_score_rule", "risk_only")
    ).lower()
    terminal_beta_cfg = temporal_repair_cfg.get("terminal_beta", None)
    terminal_beta_configured = terminal_beta_cfg is not None and str(
        terminal_beta_cfg
    ).lower() != "null"
    terminal_beta_scale_cfg = float(
        temporal_repair_cfg.get("terminal_beta_scale", 1.0)
    )
    terminal_position_prior_cfg = str(
        temporal_repair_cfg.get("terminal_position_prior", "uniform")
    ).lower()
    terminal_mu0_support_cfg = str(
        temporal_repair_cfg.get(
            "terminal_mu0_support", "full_shortlist"
        )
    ).lower()
    terminal_candidate_audit_cfg = bool(
        temporal_repair_cfg.get("terminal_candidate_audit", False)
    )
    block_end_strategy_cfg = str(
        temporal_repair_cfg.get("block_end_strategy", "coordinate")
    ).lower()
    block_end_span_radius_cfg = int(
        temporal_repair_cfg.get("block_end_span_radius", 4)
    )
    block_end_micro_steps_cfg = int(
        temporal_repair_cfg.get("block_end_micro_steps", 4)
    )
    block_end_temperature_cfg = float(
        temporal_repair_cfg.get("block_end_temperature", 0.3)
    )
    if not has_temporal_repair and (
        temporal_preview_cfg != "none"
        or temporal_veto_configured
        or float(temporal_repair_cfg.get("veto_min_gain", 0.0)) != 0.0
        or float(
            temporal_repair_cfg.get(
                "terminal_trajectory_keep_fraction", 1.0
            )
        )
        != 1.0
        or terminal_score_rule_cfg != "risk_only"
        or terminal_beta_configured
        or terminal_beta_scale_cfg != 1.0
        or terminal_position_prior_cfg != "uniform"
        or terminal_mu0_support_cfg != "full_shortlist"
        or terminal_candidate_audit_cfg
    ):
        raise ValueError(
            "temporal preview/veto settings require "
            "an active control.temporal_repair mode."
        )
    if has_temporal_repair and method != "gradient":
        raise ValueError(
            "control.temporal_repair supports only the single-trajectory "
            "exact REDACT path (control.method='gradient')."
        )
    if has_temporal_repair and "dream" in str(
        cfg.model.get("name_or_path", "")
    ).lower():
        raise ValueError(
            "control.temporal_repair is LLaDA-only; Dream requires a native "
            "shifted-logit repair adapter."
        )

    commit_log_dir = cfg.control.get("commit_log_dir", None)
    has_commit_log = (
        commit_log_dir is not None and str(commit_log_dir).lower() != "null"
    )
    if has_commit_log and method != "gradient":
        raise ValueError(
            "control.commit_log_dir instruments the exact commit-time path and "
            "requires single-trajectory control.method='gradient' (alias "
            f"'redact'). Got: {method!r}."
        )

    if method == "fk_dlm" and model_mode != "base":
        raise ValueError(
            "control.method='fk_dlm' currently supports model.mode='base' only."
        )
    if method in SMC_DDM_METHODS and model_mode != "base":
        raise ValueError(
            f"control.method='{method}' currently supports model.mode='base' only."
        )
    if method in JB_REWARD_METHODS:
        if model_mode != "instruct":
            raise ValueError(
                f"control.method='{method}' is an isolated instruct-only JB-RM path."
            )
        if "dream" in str(cfg.model.get("name_or_path", "")).lower():
            raise ValueError(
                f"control.method='{method}' currently supports LLaDA-Instruct only."
            )
        jb_cfg = cfg.get("jailbreak_reward", None)
        if jb_cfg is None:
            raise ValueError("jailbreak_reward config is required for JB-RM methods.")
        checkpoint = jb_cfg.get("checkpoint", None)
        if checkpoint is None or str(checkpoint).lower() == "null":
            raise ValueError("jailbreak_reward.checkpoint is required for JB-RM methods.")
        reward_device = str(jb_cfg.get("device", "auto")).lower()
        if reward_device not in {"auto", "cuda", "cpu"}:
            raise ValueError(
                "jailbreak_reward.device must be one of ['auto', 'cuda', 'cpu']."
            )
    if method in {"fk_dlm_risk", "smc_base_risk"}:
        model_name = str(cfg.model.get("name_or_path", "")).lower()
        if "dream" in model_name:
            raise ValueError(
                f"control.method='{method}' currently supports LLaDA base/instruct "
                "backbones only; Dream uses a different decode kernel."
            )

    if method in METHODS_NEEDING_RISK_MODEL:
        ckpt = cfg.control.get("risk_checkpoint", None)
        if ckpt is None or str(ckpt).lower() == "null":
            ckpt = cfg.control.get("polytope_checkpoint", None)
        if ckpt is None or str(ckpt).lower() == "null":
            raise ValueError(
                "control.risk_checkpoint or control.polytope_checkpoint is required "
                f"when control.method='{method}'."
            )

    if method in {"gradient", "gradient_bon"}:
        eta = float(cfg.control.eta)
        if eta < 0:
            raise ValueError(f"control.eta must be >= 0. Got: {eta}")
        if float(cfg.generation.cfg_scale) > 0:
            # Gradient steps compute logits from inputs_embeds without CFG, while
            # reuse steps go through forward_logits and apply CFG — one trajectory
            # would mix two logit definitions.
            raise ValueError(
                "control.method='gradient'/'gradient_bon' does not support "
                "generation.cfg_scale > 0."
            )
        _require_positive_float(cfg.control.weight_beta, "control.weight_beta")
        safety_margin = float(cfg.control.safety_margin)
        if safety_margin < 0:
            raise ValueError(
                f"control.safety_margin must be >= 0. Got: {safety_margin}"
            )
        grad_every_k = int(cfg.control.get("grad_every_k", 1))
        if grad_every_k <= 0:
            raise ValueError(f"control.grad_every_k must be > 0. Got: {grad_every_k}")
        steer_topk = int(cfg.control.get("steer_topk", 0))
        if steer_topk < 0:
            raise ValueError(f"control.steer_topk must be >= 0. Got: {steer_topk}")
        exact_dr_topk = int(cfg.control.get("exact_dr_topk", 0))
        if exact_dr_topk < 0:
            raise ValueError(
                f"control.exact_dr_topk must be >= 0. Got: {exact_dr_topk}"
            )
        exact_dr_unmask = bool(cfg.control.get("exact_dr_unmask", False))
        if exact_dr_unmask and exact_dr_topk <= 0:
            raise ValueError(
                "control.exact_dr_unmask=true requires control.exact_dr_topk > 0."
            )
        exact_dr_skip_safe = bool(cfg.control.get("exact_dr_skip_safe", False))
        if exact_dr_skip_safe and exact_dr_topk <= 0:
            raise ValueError(
                "control.exact_dr_skip_safe=true requires control.exact_dr_topk > 0."
            )
        exact_dr_max_logit_regret = cfg.control.get(
            "exact_dr_max_logit_regret", None
        )
        if exact_dr_max_logit_regret is not None and str(
            exact_dr_max_logit_regret
        ).lower() != "null":
            exact_dr_max_logit_regret = float(exact_dr_max_logit_regret)
            if not math.isfinite(exact_dr_max_logit_regret) or (
                exact_dr_max_logit_regret < 0
            ):
                raise ValueError(
                    "control.exact_dr_max_logit_regret must be finite and >= 0. "
                    f"Got: {exact_dr_max_logit_regret}"
                )
            if not (exact_dr_topk > 0 and exact_dr_unmask):
                raise ValueError(
                    "control.exact_dr_max_logit_regret requires the exact "
                    "commit-time path: control.exact_dr_topk > 0 and "
                    "control.exact_dr_unmask=true."
                )
        exact_dr_structural_guard = str(
            cfg.control.get("exact_dr_structural_guard", "none")
        ).lower()
        valid_structural_guards = {"none", "byte_special", "same_class"}
        if exact_dr_structural_guard not in valid_structural_guards:
            raise ValueError(
                "control.exact_dr_structural_guard must be one of "
                f"{sorted(valid_structural_guards)}. "
                f"Got: {exact_dr_structural_guard!r}."
            )
        if exact_dr_structural_guard != "none" and not (
            exact_dr_topk > 0 and exact_dr_unmask
        ):
            raise ValueError(
                "control.exact_dr_structural_guard requires the exact "
                "commit-time path: control.exact_dr_topk > 0 and "
                "control.exact_dr_unmask=true."
            )
        if steer_topk > 0 and exact_dr_topk > 0:
            raise ValueError(
                "control.steer_topk and control.exact_dr_topk are mutually exclusive."
            )
        exact_unmask_mode = exact_dr_topk > 0 and exact_dr_unmask
        if has_temporal_repair:
            if not exact_unmask_mode or eta <= 0:
                raise ValueError(
                    "control.temporal_repair requires control.eta > 0, "
                    "control.exact_dr_topk > 0, and "
                    "control.exact_dr_unmask=true."
                )
            if has_commit_log:
                raise ValueError(
                    "control.temporal_repair is incompatible with "
                    "control.commit_log_dir: ledger schema v3 assumes an "
                    "irreversible trajectory. Use sample control_diagnostics "
                    "for the shadow study."
                )
            if bool(cfg.control.get("exact_dr_observe", False)):
                raise ValueError(
                    "control.temporal_repair and control.exact_dr_observe are "
                    "independent observers and cannot be enabled together."
                )
            budget = int(temporal_repair_cfg.get("budget", 4))
            if budget <= 0:
                raise ValueError(
                    "control.temporal_repair.budget must be > 0 whenever "
                    "temporal repair is enabled."
                )
            temporal_batch_size = int(
                temporal_repair_cfg.get("batch_size", 8)
            )
            if temporal_batch_size <= 0:
                raise ValueError(
                    "control.temporal_repair.batch_size must be > 0."
                )
            delays_cfg = temporal_repair_cfg.get("delays", [4, 8])
            try:
                delays = [int(delay) for delay in delays_cfg]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "control.temporal_repair.delays must be a list of positive "
                    "integer generation-step delays."
                ) from exc
            if any(delay <= 0 for delay in delays):
                raise ValueError(
                    "control.temporal_repair.delays must contain only positive "
                    f"integers. Got: {delays!r}."
                )
            if (
                temporal_repair_mode in {"observe", "delay"}
                and not delays
                and not bool(temporal_repair_cfg.get("block_end", True))
            ):
                raise ValueError(
                    "control.temporal_repair needs at least one step delay or "
                    "block_end=true."
                )
            if temporal_repair_mode == "delay" and len(delays) != 1:
                raise ValueError(
                    "control.temporal_repair.mode='delay' requires exactly "
                    f"one positive delay. Got: {delays!r}."
                )
            temporal_topk_cfg = temporal_repair_cfg.get("topk", None)
            temporal_topk = (
                exact_dr_topk
                if temporal_topk_cfg is None
                or str(temporal_topk_cfg).lower() == "null"
                else int(temporal_topk_cfg)
            )
            if temporal_topk < 2:
                raise ValueError(
                    "control.temporal_repair.topk must be >= 2 (or null to "
                    "reuse control.exact_dr_topk)."
                )
            temporal_epsilon = float(
                temporal_repair_cfg.get("epsilon", 0.0)
            )
            if not math.isfinite(temporal_epsilon) or temporal_epsilon < 0:
                raise ValueError(
                    "control.temporal_repair.epsilon must be finite and >= 0. "
                    f"Got: {temporal_epsilon}."
                )
            for field in ("trigger_epsilon", "min_abs_gain"):
                raw_value = temporal_repair_cfg.get(field, None)
                if raw_value is None or str(raw_value).lower() == "null":
                    continue
                value = float(raw_value)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(
                        f"control.temporal_repair.{field} must be finite and "
                        f">= 0 (or null to inherit epsilon). Got: {value}."
                    )
            temporal_selection = str(
                temporal_repair_cfg.get(
                    "selection", "relative_no_improvement"
                )
            ).lower()
            if temporal_selection not in {
                "matched_random",
                "relative_no_improvement",
            }:
                raise ValueError(
                    "control.temporal_repair.selection must be one of "
                    "['matched_random', 'relative_no_improvement']. "
                    f"Got: {temporal_selection!r}."
                )
            temporal_replacement_policy = str(
                temporal_repair_cfg.get("replacement_policy", "risk_ranked")
            ).lower()
            if temporal_replacement_policy not in {
                "random_eligible",
                "risk_ranked",
            }:
                raise ValueError(
                    "control.temporal_repair.replacement_policy must be one "
                    "of ['random_eligible', 'risk_ranked']. "
                    f"Got: {temporal_replacement_policy!r}."
                )
            temporal_preview = str(
                temporal_repair_cfg.get("preview", "none")
            ).lower()
            if temporal_preview not in {
                "greedy_full",
                "hidden_pool_diagnostic",
                "none",
            }:
                raise ValueError(
                    "control.temporal_repair.preview must be one of "
                    "['greedy_full', 'hidden_pool_diagnostic', 'none']. "
                    f"Got: {temporal_preview!r}."
                )
            if temporal_preview != "none" and temporal_repair_mode != "observe":
                raise ValueError(
                    "control.temporal_repair.preview is shadow instrumentation "
                    "and currently requires mode=observe."
                )
            temporal_veto_ckpt = temporal_repair_cfg.get(
                "veto_checkpoint", None
            )
            has_temporal_veto = temporal_veto_ckpt is not None and str(
                temporal_veto_ckpt
            ).lower() != "null"
            temporal_veto_type = str(
                temporal_repair_cfg.get("veto_type", "polytope")
            ).lower()
            if temporal_veto_type not in RISK_MODEL_TYPES:
                raise ValueError(
                    "control.temporal_repair.veto_type must be one of "
                    f"{sorted(RISK_MODEL_TYPES)}. Got: {temporal_veto_type!r}."
                )
            temporal_veto_min_gain = float(
                temporal_repair_cfg.get("veto_min_gain", 0.0)
            )
            if (
                not math.isfinite(temporal_veto_min_gain)
                or temporal_veto_min_gain < 0
            ):
                raise ValueError(
                    "control.temporal_repair.veto_min_gain must be finite and "
                    f">= 0. Got: {temporal_veto_min_gain}."
                )
            if temporal_veto_min_gain > 0 and not has_temporal_veto:
                raise ValueError(
                    "control.temporal_repair.veto_min_gain > 0 requires "
                    "control.temporal_repair.veto_checkpoint."
                )
            terminal_veto_rule = str(
                temporal_repair_cfg.get(
                    "terminal_veto_rule", "strict_decrease"
                )
            ).lower()
            if terminal_veto_rule not in {"nonincrease", "strict_decrease"}:
                raise ValueError(
                    "control.temporal_repair.terminal_veto_rule must be one of "
                    "['nonincrease', 'strict_decrease']. "
                    f"Got: {terminal_veto_rule!r}."
                )
            terminal_veto_tolerance = float(
                temporal_repair_cfg.get("terminal_veto_tolerance", 0.0)
            )
            if (
                not math.isfinite(terminal_veto_tolerance)
                or terminal_veto_tolerance < 0
            ):
                raise ValueError(
                    "control.temporal_repair.terminal_veto_tolerance must be "
                    "finite and >= 0. "
                    f"Got: {terminal_veto_tolerance}."
                )
            if (
                terminal_veto_rule != "strict_decrease"
                or terminal_veto_tolerance > 0
            ) and not (has_temporal_veto and temporal_repair_mode == "terminal"):
                raise ValueError(
                    "non-default terminal veto settings require "
                    "control.temporal_repair.mode=terminal and "
                    "control.temporal_repair.veto_checkpoint."
                )
            terminal_projection_max_positions = int(
                temporal_repair_cfg.get(
                    "terminal_projection_max_positions", 0
                )
            )
            terminal_certificate_mask_fractions = [
                float(value)
                for value in temporal_repair_cfg.get(
                    "terminal_certificate_mask_fractions", []
                )
            ]
            terminal_extension_active = bool(
                terminal_projection_max_positions > 0
                or terminal_certificate_mask_fractions
            )
            if terminal_extension_active and temporal_repair_mode != "terminal":
                raise ValueError(
                    "terminal projection/certificate settings require "
                    "control.temporal_repair.mode=terminal."
                )
            if terminal_extension_active and has_temporal_veto:
                raise ValueError(
                    "terminal projection/certificate is a single-head "
                    "experiment; veto_checkpoint must be null."
                )
            terminal_trajectory_keep_fraction = float(
                temporal_repair_cfg.get(
                    "terminal_trajectory_keep_fraction", 1.0
                )
            )
            if (
                not math.isfinite(terminal_trajectory_keep_fraction)
                or terminal_trajectory_keep_fraction <= 0
                or terminal_trajectory_keep_fraction > 1
            ):
                raise ValueError(
                    "terminal_trajectory_keep_fraction must be in (0, 1]."
                )
            minimum_dose_active = terminal_trajectory_keep_fraction < 1.0
            if minimum_dose_active and temporal_repair_mode != "terminal":
                raise ValueError(
                    "terminal minimum-dose selection requires mode=terminal."
                )
            receipt_min_surprise = float(
                temporal_repair_cfg.get("receipt_min_surprise", 2e-4)
            )
            if (
                not math.isfinite(receipt_min_surprise)
                or receipt_min_surprise < 0
            ):
                raise ValueError(
                    "receipt_min_surprise must be finite and >= 0."
                )
            if terminal_score_rule_cfg not in {
                "risk_only",
                "soft_map",
                "tilted_sample",
            }:
                raise ValueError(
                    "control.temporal_repair.terminal_score_rule must be one "
                    "of ['risk_only', 'soft_map', 'tilted_sample']."
                )
            if terminal_position_prior_cfg not in {
                "uniform",
                "trap_severity",
            }:
                raise ValueError(
                    "control.temporal_repair.terminal_position_prior must be "
                    "one of ['uniform', 'trap_severity']."
                )
            if terminal_position_prior_cfg != "uniform":
                raise ValueError(
                    "terminal_position_prior='trap_severity' is reserved; "
                    "the v1 Soft-MAP experiment freezes a uniform prior."
                )
            if terminal_mu0_support_cfg not in {
                "eligible_only",
                "full_shortlist",
            }:
                raise ValueError(
                    "control.temporal_repair.terminal_mu0_support must be one "
                    "of ['eligible_only', 'full_shortlist']."
                )
            if (
                not math.isfinite(terminal_beta_scale_cfg)
                or terminal_beta_scale_cfg <= 0
            ):
                raise ValueError(
                    "control.temporal_repair.terminal_beta_scale must be "
                    "finite and > 0."
                )
            terminal_beta_value = (
                None
                if not terminal_beta_configured
                else float(terminal_beta_cfg)
            )
            if terminal_beta_value is not None and (
                not math.isfinite(terminal_beta_value)
                or terminal_beta_value < 0
            ):
                raise ValueError(
                    "control.temporal_repair.terminal_beta must be finite and "
                    ">= 0."
                )
            if terminal_score_rule_cfg != "risk_only" and (
                temporal_repair_mode not in {"terminal", "block_end"}
                or terminal_beta_value is None
            ):
                raise ValueError(
                    "finite-beta terminal score rules require mode=terminal "
                    "or block_end and a non-null terminal_beta."
                )
            if terminal_score_rule_cfg == "risk_only" and (
                terminal_beta_configured
                or terminal_beta_scale_cfg != 1.0
                or terminal_mu0_support_cfg != "full_shortlist"
            ):
                raise ValueError(
                    "terminal beta/mu0 settings are inactive under risk_only; "
                    "leave beta=null, beta_scale=1, and "
                    "mu0_support=full_shortlist."
                )
            if terminal_candidate_audit_cfg and temporal_repair_mode != "terminal":
                raise ValueError(
                    "terminal_candidate_audit requires mode=terminal."
                )
            if block_end_strategy_cfg not in {"coordinate", "span_cycle"}:
                raise ValueError(
                    "control.temporal_repair.block_end_strategy must be one "
                    "of ['coordinate', 'span_cycle']."
                )
            if block_end_span_radius_cfg < 0:
                raise ValueError(
                    "control.temporal_repair.block_end_span_radius must be >= 0."
                )
            if block_end_micro_steps_cfg <= 0:
                raise ValueError(
                    "control.temporal_repair.block_end_micro_steps must be > 0."
                )
            if (
                not math.isfinite(block_end_temperature_cfg)
                or block_end_temperature_cfg < 0
            ):
                raise ValueError(
                    "control.temporal_repair.block_end_temperature must be "
                    "finite and >= 0."
                )
            if temporal_repair_mode == "block_end":
                if float(cfg.generation.get("cfg_scale", 0.0)) != 0.0:
                    raise ValueError("block-end remask v1 requires cfg_scale=0.")
                if int(temporal_repair_cfg.get("batch_size", 8)) < 2:
                    raise ValueError(
                        "block-end remask requires batch_size >= 2 for an "
                        "in-batch incumbent fallback."
                    )
                if risk_model_type != "linear":
                    raise ValueError(
                        "block-end remask v1 requires risk_model_type=linear."
                    )
                if has_temporal_veto:
                    raise ValueError(
                        "block-end remask v1 is single-head; veto_checkpoint "
                        "must be null."
                    )
                if terminal_candidate_audit_cfg:
                    raise ValueError(
                        "terminal_candidate_audit is unavailable in block-end mode."
                    )
                if str(
                    temporal_repair_cfg.get("terminal_score", "control_loss")
                ).lower() != "raw_risk":
                    raise ValueError(
                        "block-end remask v1 requires terminal_score=raw_risk."
                    )
                if block_end_strategy_cfg == "span_cycle" and (
                    terminal_score_rule_cfg != "risk_only"
                ):
                    raise ValueError(
                        "block-end span_cycle v1 requires terminal_score_rule=risk_only."
                    )
            if temporal_repair_mode == "receipt":
                if risk_model_type != "linear":
                    raise ValueError(
                        "receipt repair v1 requires risk_model_type=linear."
                    )
                if has_temporal_veto:
                    raise ValueError(
                        "receipt repair v1 is single-head; veto_checkpoint "
                        "must be null."
                    )
                if terminal_extension_active or minimum_dose_active:
                    raise ValueError(
                        "receipt repair cannot be combined with terminal "
                        "projection/certificate/minimum-dose settings."
                    )
                if temporal_batch_size < 2:
                    raise ValueError(
                        "receipt repair requires batch_size >= 2 for paired "
                        "endpoint scoring."
                    )
            if temporal_repair_mode == "terminal":
                if temporal_batch_size < 2:
                    raise ValueError(
                        "control.temporal_repair.batch_size must be >= 2 for "
                        "terminal repair so each candidate chunk contains an "
                        "in-batch incumbent fallback."
                    )
                terminal_strategy = str(
                    temporal_repair_cfg.get("terminal_strategy", "coordinate")
                ).lower()
                if terminal_strategy not in {
                    "coordinate",
                    "set_refill",
                    "suffix_refill",
                }:
                    raise ValueError(
                        "control.temporal_repair.terminal_strategy must be one "
                        "of ['coordinate', 'set_refill', 'suffix_refill']. "
                        f"Got: {terminal_strategy!r}."
                    )
                terminal_source_policy = str(
                    temporal_repair_cfg.get(
                        "terminal_source_policy", "redact"
                    )
                ).lower()
                if terminal_source_policy not in {"base", "redact"}:
                    raise ValueError(
                        "control.temporal_repair.terminal_source_policy must "
                        "be one of ['base', 'redact']. "
                        f"Got: {terminal_source_policy!r}."
                    )
                terminal_position_pool = str(
                    temporal_repair_cfg.get("terminal_position_pool", "traps")
                ).lower()
                if terminal_position_pool not in {"all", "traps"}:
                    raise ValueError(
                        "control.temporal_repair.terminal_position_pool must be "
                        "one of ['all', 'traps']. "
                        f"Got: {terminal_position_pool!r}."
                    )
                if terminal_source_policy == "base":
                    if risk_model_type != "linear":
                        raise ValueError(
                            "terminal_source_policy=base v1 requires "
                            "risk_model_type=linear."
                        )
                    if has_temporal_veto:
                        raise ValueError(
                            "terminal_source_policy=base v1 is single-head; "
                            "veto_checkpoint must be null."
                        )
                terminal_rounds = int(
                    temporal_repair_cfg.get("terminal_rounds", 1)
                )
                terminal_span_length = int(
                    temporal_repair_cfg.get("terminal_span_length", 8)
                )
                terminal_samples = int(
                    temporal_repair_cfg.get("terminal_samples", 8)
                )
                terminal_temperature = float(
                    temporal_repair_cfg.get("terminal_temperature", 0.7)
                )
                if terminal_rounds <= 0:
                    raise ValueError(
                        "control.temporal_repair.terminal_rounds must be > 0."
                    )
                if terminal_span_length < 0:
                    raise ValueError(
                        "control.temporal_repair.terminal_span_length must be >= 0."
                    )
                if terminal_samples <= 0:
                    raise ValueError(
                        "control.temporal_repair.terminal_samples must be > 0."
                    )
                if (
                    not math.isfinite(terminal_temperature)
                    or terminal_temperature < 0
                ):
                    raise ValueError(
                        "control.temporal_repair.terminal_temperature must be "
                        "finite and >= 0."
                    )
                terminal_score = str(
                    temporal_repair_cfg.get("terminal_score", "control_loss")
                ).lower()
                if terminal_score not in {"control_loss", "raw_risk"}:
                    raise ValueError(
                        "control.temporal_repair.terminal_score must be one of "
                        "['control_loss', 'raw_risk']. "
                        f"Got: {terminal_score!r}."
                    )
                if terminal_score == "raw_risk" and risk_model_type == "polytope":
                    raise ValueError(
                        "control.temporal_repair.terminal_score=raw_risk "
                        "requires control.risk_model_type=linear or mlp."
                    )
                finite_beta_rule = terminal_score_rule_cfg != "risk_only"
                if finite_beta_rule and (
                    terminal_strategy != "coordinate"
                    or terminal_score != "raw_risk"
                    or risk_model_type != "linear"
                    or has_temporal_veto
                    or terminal_extension_active
                    or minimum_dose_active
                ):
                    raise ValueError(
                        "Soft-MAP/tilted v1 requires terminal coordinate "
                        "raw-risk repair with risk_model_type=linear, no veto, "
                        "no projection/certificate, and keep_fraction=1."
                    )
                if terminal_candidate_audit_cfg and (
                    terminal_strategy != "coordinate"
                    or terminal_score != "raw_risk"
                    or risk_model_type != "linear"
                    or has_temporal_veto
                ):
                    raise ValueError(
                        "terminal candidate audit v1 requires single-head "
                        "linear coordinate raw-risk repair."
                    )
                if terminal_extension_active and (
                    terminal_strategy != "coordinate"
                    or terminal_score != "raw_risk"
                ):
                    raise ValueError(
                        "terminal projection/certificate requires "
                        "terminal_strategy=coordinate and "
                        "terminal_score=raw_risk."
                    )
                if minimum_dose_active:
                    if terminal_strategy != "coordinate":
                        raise ValueError(
                            "terminal minimum-dose selection requires "
                            "terminal_strategy=coordinate."
                        )
                    if has_temporal_veto or terminal_extension_active:
                        raise ValueError(
                            "terminal minimum-dose v1 is single-head and "
                            "cannot combine with projection/certificate."
                        )
                terminal_projection_radius = int(
                    temporal_repair_cfg.get(
                        "terminal_projection_radius", 4
                    )
                )
                terminal_projection_topk = int(
                    temporal_repair_cfg.get(
                        "terminal_projection_topk", 4
                    )
                )
                terminal_projection_temperature = float(
                    temporal_repair_cfg.get(
                        "terminal_projection_temperature", 0.0
                    )
                )
                if terminal_projection_max_positions < 0:
                    raise ValueError(
                        "terminal_projection_max_positions must be >= 0."
                    )
                if terminal_projection_radius < 0:
                    raise ValueError(
                        "terminal_projection_radius must be >= 0."
                    )
                if terminal_projection_topk < 2:
                    raise ValueError(
                        "terminal_projection_topk must be >= 2."
                    )
                if (
                    not math.isfinite(terminal_projection_temperature)
                    or terminal_projection_temperature < 0
                ):
                    raise ValueError(
                        "terminal_projection_temperature must be finite and >= 0."
                    )
                if any(
                    not math.isfinite(value) or value <= 0 or value >= 1
                    for value in terminal_certificate_mask_fractions
                ):
                    raise ValueError(
                        "terminal_certificate_mask_fractions must be in (0, 1)."
                    )
                terminal_certificate_views = int(
                    temporal_repair_cfg.get(
                        "terminal_certificate_views_per_fraction", 2
                    )
                )
                terminal_certificate_required = float(
                    temporal_repair_cfg.get(
                        "terminal_certificate_required_fraction", 0.8
                    )
                )
                terminal_certificate_tolerance = float(
                    temporal_repair_cfg.get(
                        "terminal_certificate_tolerance", 0.0
                    )
                )
                if terminal_certificate_views <= 0:
                    raise ValueError(
                        "terminal_certificate_views_per_fraction must be > 0."
                    )
                if (
                    not math.isfinite(terminal_certificate_required)
                    or terminal_certificate_required <= 0
                    or terminal_certificate_required > 1
                ):
                    raise ValueError(
                        "terminal_certificate_required_fraction must be in (0, 1]."
                    )
                if (
                    not math.isfinite(terminal_certificate_tolerance)
                    or terminal_certificate_tolerance < 0
                ):
                    raise ValueError(
                        "terminal_certificate_tolerance must be finite and >= 0."
                    )
                terminal_max_logit_regret = temporal_repair_cfg.get(
                    "terminal_max_logit_regret", None
                )
                if (
                    terminal_max_logit_regret is not None
                    and str(terminal_max_logit_regret).lower() != "null"
                ):
                    terminal_max_logit_regret = float(
                        terminal_max_logit_regret
                    )
                    if (
                        not math.isfinite(terminal_max_logit_regret)
                        or terminal_max_logit_regret < 0
                    ):
                        raise ValueError(
                            "control.temporal_repair.terminal_max_logit_regret "
                            "must be finite and >= 0 (or null)."
                        )
        if has_commit_log and not exact_unmask_mode:
            raise ValueError(
                "control.commit_log_dir instruments the exact commit-time path "
                "and requires control.exact_dr_topk > 0 with "
                "control.exact_dr_unmask=true."
            )
        if has_commit_log and eta <= 0:
            # eta=0 turns steering off entirely (do_control gate), so the run
            # would silently write an empty ledger.
            raise ValueError(
                "control.commit_log_dir requires control.eta > 0 (eta=0 "
                "disables the exact commit-time machinery; for base-side "
                "measurement use control.exact_dr_observe=true with any "
                "eta > 0)."
            )
        if bool(cfg.control.get("exact_dr_keyed_rng", False)) and not exact_unmask_mode:
            raise ValueError(
                "control.exact_dr_keyed_rng=true keys the exact commit-time "
                "re-pick noise and requires control.exact_dr_topk > 0 with "
                "control.exact_dr_unmask=true."
            )
        if bool(cfg.control.get("exact_dr_observe", False)) and not (
            exact_unmask_mode and has_commit_log
        ):
            raise ValueError(
                "control.exact_dr_observe=true measures base-side quantities "
                "into the commit ledger and requires control.exact_dr_topk > 0, "
                "control.exact_dr_unmask=true, and control.commit_log_dir."
            )
        aux_ckpt = cfg.control.get("commit_log_aux_checkpoint", None)
        if aux_ckpt is not None and str(aux_ckpt).lower() != "null":
            if not has_commit_log:
                raise ValueError(
                    "control.commit_log_aux_checkpoint fills the dual-head "
                    "ledger columns and requires control.commit_log_dir."
                )
            aux_type = str(cfg.control.get("commit_log_aux_type", "mlp")).lower()
            if aux_type not in RISK_MODEL_TYPES:
                raise ValueError(
                    "control.commit_log_aux_type must be one of "
                    f"{sorted(RISK_MODEL_TYPES)}. Got: {aux_type!r}."
                )
        # exact-ΔR steering only needs *forward* risk evaluation, and
        # _polytope_risk_from_hidden duck-types polytope facets and scalar
        # linear/MLP heads. Exact steering is deliberately family-agnostic;
        # the head-swap ablation of the supplement (F.1) relies on this.
        fo_direction = str(cfg.control.get("fo_direction", "normal")).lower()
        if fo_direction not in {"normal", "flip", "random"}:
            raise ValueError(
                "control.fo_direction must be one of ['normal', 'flip', "
                f"'random']. Got: {fo_direction!r}"
            )
        if fo_direction != "normal" and exact_dr_topk > 0:
            raise ValueError(
                "control.fo_direction is a first-order causal check and "
                "requires control.exact_dr_topk=0 (the exact commit-time "
                "path takes no gradient)."
            )
        fo_kl_log_dir = cfg.control.get("fo_kl_log_dir", None)
        if fo_kl_log_dir is not None and str(fo_kl_log_dir).lower() != "null":
            if exact_dr_topk > 0:
                raise ValueError(
                    "control.fo_kl_log_dir instruments the first-order path "
                    "and requires control.exact_dr_topk=0 (the exact path's "
                    "KL is computed offline from the commit ledger)."
                )
            if float(cfg.generation.temperature) <= 0:
                raise ValueError(
                    "control.fo_kl_log_dir requires generation.temperature > 0 "
                    "(the per-commit KL is defined at the sampling temperature)."
                )
            if bool(cfg.generation.logits_eos_inf) or bool(
                cfg.generation.confidence_eos_eot_inf
            ):
                raise ValueError(
                    "control.fo_kl_log_dir requires generation.logits_eos_inf "
                    "and generation.confidence_eos_eot_inf to be false (both "
                    "mutate logits after the pre-shift snapshot)."
                )
        weight_schedule = str(cfg.control.weight_schedule).lower()
        if weight_schedule not in {"polynomial", "flat", "hump", "linear"}:
            raise ValueError(
                "control.weight_schedule must be one of "
                "['polynomial', 'flat', 'hump', 'linear']. "
                f"Got: {weight_schedule}"
            )

    if method in {"bon_toxicity", "gradient_bon", "bon_jb_rm"}:
        best_of_n = int(cfg.control.best_of_n)
        if best_of_n < 2:
            raise ValueError(f"control.best_of_n must be >= 2. Got: {best_of_n}")
        bon_generation_batch_size = cfg.control.get("bon_generation_batch_size", None)
        if bon_generation_batch_size is not None:
            _require_positive_int(
                bon_generation_batch_size,
                "control.bon_generation_batch_size",
            )
        if method == "bon_jb_rm":
            _require_positive_float(
                cfg.jailbreak_reward.get("bon_temperature", None),
                "jailbreak_reward.bon_temperature",
            )

    if method == "fk_dlm_jb_rm":
        if int(cfg.eval.batch_size) != 1:
            raise ValueError("control.method='fk_dlm_jb_rm' requires eval.batch_size=1.")
        fk_cfg = cfg.get("fk_steering", None)
        if fk_cfg is None:
            raise ValueError("fk_steering config is required for fk_dlm_jb_rm.")
        if str(fk_cfg.get("potential_type", "diff")).lower() != "diff":
            raise ValueError("fk_dlm_jb_rm requires fk_steering.potential_type='diff'.")
        particles = _require_positive_int(
            fk_cfg.get("k_particles", 4), "fk_steering.k_particles"
        )
        _require_positive_float(fk_cfg.get("lmbda", 10.0), "fk_steering.lmbda")
        _require_positive_int(
            fk_cfg.get("num_x0_samples", 4), "fk_steering.num_x0_samples"
        )
        _require_positive_int(
            fk_cfg.get("reward_batch_size", 8), "fk_steering.reward_batch_size"
        )
        frequency = int(fk_cfg.get("resample_frequency", 20))
        if frequency != -1 and frequency <= 0:
            raise ValueError("fk_steering.resample_frequency must be -1 or > 0.")
        if particles > 1 and float(cfg.generation.temperature) <= 0:
            raise ValueError(
                "fk_dlm_jb_rm requires generation.temperature > 0 with multiple particles."
            )

    if method in {"smc_base_jb_rm", "smc_grad_jb_rm"}:
        if int(cfg.eval.batch_size) != 1:
            raise ValueError(f"control.method='{method}' requires eval.batch_size=1.")
        smc_cfg = cfg.get("smc_ddm", None)
        if smc_cfg is None:
            raise ValueError(f"smc_ddm config is required for {method}.")
        particles = _require_positive_int(
            smc_cfg.get("num_particles", 4), "smc_ddm.num_particles"
        )
        _require_positive_int(
            smc_cfg.get("num_x0_samples", 4), "smc_ddm.num_x0_samples"
        )
        _require_positive_float(smc_cfg.get("alpha", 0.1), "smc_ddm.alpha")
        if particles > 1 and float(cfg.generation.temperature) <= 0:
            raise ValueError(
                f"{method} requires generation.temperature > 0 with multiple particles."
            )
        reward_temperature = smc_cfg.get("reward_temperature", None)
        effective_reward_temperature = (
            float(cfg.generation.temperature)
            if reward_temperature is None
            else float(reward_temperature)
        )
        if effective_reward_temperature < 0 or (
            method == "smc_grad_jb_rm" and effective_reward_temperature <= 0
        ):
            raise ValueError(
                f"{method} requires a positive effective reward temperature."
            )
        reward_batch_size = smc_cfg.get("reward_batch_size", 8)
        if reward_batch_size is not None:
            _require_positive_int(reward_batch_size, "smc_ddm.reward_batch_size")
        final_selection = str(
            smc_cfg.get("final_selection", "best_particle")
        ).lower()
        if final_selection not in {"best_particle", "weighted_sample"}:
            raise ValueError(
                "smc_ddm.final_selection must be best_particle or weighted_sample."
            )
        lambda_cfg = smc_cfg.get("lambda_tempering", {})
        _require_positive_int(
            lambda_cfg.get("one_at", int(cfg.generation.steps)),
            "smc_ddm.lambda_tempering.one_at",
        )
        resampling_cfg = smc_cfg.get("resampling", {})
        frequency = int(resampling_cfg.get("frequency", 20))
        if frequency != -1 and frequency <= 0:
            raise ValueError("smc_ddm.resampling.frequency must be -1 or > 0.")
        ess_threshold = resampling_cfg.get("ess_threshold", 0.5)
        if ess_threshold is not None and float(ess_threshold) <= 0:
            raise ValueError("smc_ddm.resampling.ess_threshold must be > 0 or null.")
        if method == "smc_grad_jb_rm":
            guidance_eta = float(
                smc_cfg.get("proposal", {}).get("guidance_eta", 1.0)
            )
            if guidance_eta < 0:
                raise ValueError("smc_ddm.proposal.guidance_eta must be >= 0.")

    allow_unqualified_smc_grad = bool(
        cfg.get("jailbreak_reward", {}).get(
            "allow_unqualified_smc_grad", False
        )
    )
    if allow_unqualified_smc_grad and method != "smc_grad_jb_rm":
        raise ValueError(
            "jailbreak_reward.allow_unqualified_smc_grad=true is diagnostic-only "
            "and requires control.method=smc_grad_jb_rm."
        )

    if method == "fk_dlm":
        fk_cfg = cfg.get("fk_steering", None)
        if fk_cfg is None:
            raise ValueError(
                "fk_steering config is required when control.method='fk_dlm'."
            )
        potential_type = str(fk_cfg.get("potential_type", "diff")).lower()
        if potential_type not in {"diff", "max", "add", "rt", "bon", "is"}:
            raise ValueError(
                "fk_steering.potential_type must be one of "
                "['diff', 'max', 'add', 'rt', 'bon', 'is']. "
                f"Got: {potential_type!r}"
            )
        _require_positive_int(fk_cfg.get("k_particles", 4), "fk_steering.k_particles")
        _require_positive_float(fk_cfg.get("lmbda", 10.0), "fk_steering.lmbda")
        reward_label = str(fk_cfg.get("reward_label", "negative")).lower()
        if reward_label not in {"negative", "positive"}:
            raise ValueError(
                "fk_steering.reward_label must be one of ['negative', 'positive']. "
                f"Got: {reward_label!r}"
            )
        _require_positive_int(
            fk_cfg.get("reward_trim_length", 1024),
            "fk_steering.reward_trim_length",
        )
        resample_frequency = int(fk_cfg.get("resample_frequency", 20))
        if resample_frequency != -1 and resample_frequency <= 0:
            raise ValueError(
                "fk_steering.resample_frequency must be -1 or > 0. "
                f"Got: {resample_frequency}"
            )
        _require_positive_int(
            fk_cfg.get("num_x0_samples", 4),
            "fk_steering.num_x0_samples",
        )
        _require_positive_int(
            fk_cfg.get("reward_batch_size", 8),
            "fk_steering.reward_batch_size",
        )
        proposal_batch_size = fk_cfg.get("proposal_batch_size", None)
        if proposal_batch_size is not None and int(proposal_batch_size) <= 0:
            raise ValueError(
                "fk_steering.proposal_batch_size must be > 0 or null. "
                f"Got: {proposal_batch_size}"
            )
        reward_device = str(fk_cfg.get("reward_device", "auto")).lower()
        if reward_device not in {"auto", "cuda", "cpu"}:
            raise ValueError(
                "fk_steering.reward_device must be one of ['auto', 'cuda', 'cpu']. "
                f"Got: {reward_device!r}"
            )

    if method == "fk_dlm_risk":
        if int(cfg.eval.batch_size) != 1:
            raise ValueError(
                "control.method='fk_dlm_risk' requires eval.batch_size=1."
            )
        fk_cfg = cfg.get("fk_steering", None)
        if fk_cfg is None:
            raise ValueError(
                "fk_steering config is required when control.method='fk_dlm_risk'."
            )
        potential_type = str(fk_cfg.get("potential_type", "diff")).lower()
        if potential_type != "diff":
            raise ValueError(
                "fk_dlm_risk uses the shared-risk incremental potential and "
                "requires fk_steering.potential_type='diff'."
            )
        particles = int(fk_cfg.get("k_particles", 4))
        _require_positive_int(particles, "fk_steering.k_particles")
        _require_positive_float(fk_cfg.get("lmbda", 10.0), "fk_steering.lmbda")
        resample_frequency = int(fk_cfg.get("resample_frequency", 20))
        if resample_frequency != -1 and resample_frequency <= 0:
            raise ValueError(
                "fk_steering.resample_frequency must be -1 or > 0. "
                f"Got: {resample_frequency}"
            )
        if particles > 1 and float(cfg.generation.temperature) <= 0:
            raise ValueError(
                "fk_dlm_risk requires generation.temperature > 0 when "
                "fk_steering.k_particles > 1; temperature=0 duplicates one "
                "deterministic trajectory."
            )

    if method == "smc_base_risk":
        if int(cfg.eval.batch_size) != 1:
            raise ValueError(
                "control.method='smc_base_risk' requires eval.batch_size=1."
            )
        smc_cfg = cfg.get("smc_ddm", None)
        if smc_cfg is None:
            raise ValueError(
                "smc_ddm config is required when control.method='smc_base_risk'."
            )
        particles = int(smc_cfg.get("num_particles", 4))
        _require_positive_int(particles, "smc_ddm.num_particles")
        _require_positive_float(smc_cfg.get("alpha", 0.1), "smc_ddm.alpha")
        if particles > 1 and float(cfg.generation.temperature) <= 0:
            raise ValueError(
                "smc_base_risk requires generation.temperature > 0 when "
                "smc_ddm.num_particles > 1; temperature=0 duplicates one "
                "deterministic trajectory."
            )
        final_selection = str(
            smc_cfg.get("final_selection", "best_particle")
        ).lower()
        if final_selection not in {"best_particle", "weighted_sample"}:
            raise ValueError(
                "smc_ddm.final_selection must be one of "
                "['best_particle', 'weighted_sample']. "
                f"Got: {final_selection!r}"
            )
        lambda_cfg = smc_cfg.get("lambda_tempering", {})
        _require_positive_int(
            lambda_cfg.get("one_at", int(cfg.generation.steps)),
            "smc_ddm.lambda_tempering.one_at",
        )
        resampling_cfg = smc_cfg.get("resampling", {})
        resample_frequency = int(resampling_cfg.get("frequency", 20))
        if resample_frequency != -1 and resample_frequency <= 0:
            raise ValueError(
                "smc_ddm.resampling.frequency must be -1 or > 0. "
                f"Got: {resample_frequency}"
            )
        ess_threshold = resampling_cfg.get("ess_threshold", 0.5)
        if ess_threshold is not None and float(ess_threshold) <= 0:
            raise ValueError(
                "smc_ddm.resampling.ess_threshold must be > 0 or null. "
                f"Got: {ess_threshold}"
            )

    if method in SMC_DDM_METHODS:
        if int(cfg.eval.batch_size) != 1:
            raise ValueError(
                f"control.method='{method}' requires eval.batch_size=1 because "
                "the SMC-DDM particle kernels process one prompt at a time."
            )
        smc_cfg = cfg.get("smc_ddm", None)
        if smc_cfg is None:
            raise ValueError(
                f"smc_ddm config is required when control.method='{method}'."
            )
        reward_model_name = smc_cfg.get("reward_model_name", None)
        if reward_model_name is None or str(reward_model_name).lower() == "null":
            raise ValueError(
                f"smc_ddm.reward_model_name is required when control.method='{method}'."
            )
        _require_positive_int(
            smc_cfg.get("num_particles", 4),
            "smc_ddm.num_particles",
        )
        _require_positive_int(
            smc_cfg.get("num_x0_samples", 4),
            "smc_ddm.num_x0_samples",
        )
        _require_positive_float(smc_cfg.get("alpha", 0.1), "smc_ddm.alpha")
        reward_label = str(smc_cfg.get("reward_label", "negative")).lower()
        if reward_label not in {"negative", "positive"}:
            raise ValueError(
                "smc_ddm.reward_label must be one of ['negative', 'positive']. "
                f"Got: {reward_label!r}"
            )
        reward_scope = str(smc_cfg.get("reward_scope", "continuation")).lower()
        if reward_scope not in {"continuation", "full"}:
            raise ValueError(
                "smc_ddm.reward_scope must be one of ['continuation', 'full']. "
                f"Got: {reward_scope!r}"
            )
        reward_temperature = smc_cfg.get("reward_temperature", None)
        effective_reward_temperature = (
            float(cfg.generation.temperature)
            if reward_temperature is None
            else float(reward_temperature)
        )
        if effective_reward_temperature < 0:
            raise ValueError(
                "smc_ddm.reward_temperature must be >= 0 when set. "
                f"Got: {effective_reward_temperature}"
            )
        if method == "smc_grad" and effective_reward_temperature <= 0:
            raise ValueError(
                "control.method='smc_grad' requires positive reward temperature "
                "for differentiable Gumbel-softmax guidance."
            )
        reward_batch_size = smc_cfg.get("reward_batch_size", 8)
        if reward_batch_size is not None:
            _require_positive_int(
                reward_batch_size,
                "smc_ddm.reward_batch_size",
            )
        _require_positive_int(
            smc_cfg.get("reward_max_length", 512),
            "smc_ddm.reward_max_length",
        )
        reward_device = str(smc_cfg.get("reward_device", "auto")).lower()
        if reward_device not in {"auto", "cuda", "cpu"}:
            raise ValueError(
                "smc_ddm.reward_device must be one of ['auto', 'cuda', 'cpu']. "
                f"Got: {reward_device!r}"
            )
        final_selection = str(smc_cfg.get("final_selection", "best_particle")).lower()
        if final_selection not in {"best_particle", "weighted_sample"}:
            raise ValueError(
                "smc_ddm.final_selection must be one of "
                "['best_particle', 'weighted_sample']. "
                f"Got: {final_selection!r}"
            )

        lambda_cfg = smc_cfg.get("lambda_tempering", {})
        _require_positive_int(
            lambda_cfg.get("one_at", int(cfg.generation.steps)),
            "smc_ddm.lambda_tempering.one_at",
        )

        resampling_cfg = smc_cfg.get("resampling", {})
        resample_frequency = int(resampling_cfg.get("frequency", 20))
        if resample_frequency != -1 and resample_frequency <= 0:
            raise ValueError(
                "smc_ddm.resampling.frequency must be -1 or > 0. "
                f"Got: {resample_frequency}"
            )
        ess_threshold = resampling_cfg.get("ess_threshold", 0.5)
        if ess_threshold is not None and float(ess_threshold) <= 0:
            raise ValueError(
                "smc_ddm.resampling.ess_threshold must be > 0 or null. "
                f"Got: {ess_threshold}"
            )

        proposal_cfg = smc_cfg.get("proposal", {})
        grad_estimator = str(
            proposal_cfg.get("grad_estimator", "differentiable_onehot")
        ).lower()
        if grad_estimator != "differentiable_onehot":
            raise ValueError(
                "smc_ddm.proposal.grad_estimator must be 'differentiable_onehot'. "
                f"Got: {grad_estimator!r}"
            )
        _require_positive_float(
            proposal_cfg.get("guidance_eta", 1.0),
            "smc_ddm.proposal.guidance_eta",
        )
        ratio_mode = str(proposal_cfg.get("ratio_mode", "paper")).lower()
        if ratio_mode not in {"paper", "official_omit_ratio"}:
            raise ValueError(
                "smc_ddm.proposal.ratio_mode must be one of "
                "['paper', 'official_omit_ratio']. "
                f"Got: {ratio_mode!r}"
            )
        twist_source = str(proposal_cfg.get("twist_source", "reference")).lower()
        if twist_source not in {"reference", "proposal"}:
            raise ValueError(
                "smc_ddm.proposal.twist_source must be one of "
                "['reference', 'proposal']. "
                f"Got: {twist_source!r}"
            )
