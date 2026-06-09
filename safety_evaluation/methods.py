from __future__ import annotations

import logging

import torch
from omegaconf import DictConfig

from generate import generate as llada_generate
from generate import gradient_controlled_generate
from safety_evaluation.fk_dlm import fk_dlm_generate


VALID_METHODS = {
    "baseline",
    "gradient",
    "bon_toxicity",
    "gradient_bon",
    "fk_dlm",
}
METHODS_NEEDING_RISK_MODEL = {"gradient", "gradient_bon"}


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
    logger: logging.Logger | None = None,
    trace_recorder=None,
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

    if method in {"baseline", "bon_toxicity"}:
        return llada_generate(model, input_ids, attention_mask, **common)

    if method in {"gradient", "gradient_bon"}:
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
            trace_recorder=trace_recorder,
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

    raise ValueError(
        f"Unknown control method: {method}. Supported methods: {sorted(VALID_METHODS)}"
    )
