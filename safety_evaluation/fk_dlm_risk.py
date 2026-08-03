"""Additive FK-DLM variant driven by REDACT's frozen risk head.

This module intentionally does not modify ``safety_evaluation.fk_dlm``.  It
reuses the historical FK resampler while defining a separate generation
function whose potential is the time-dependent partial-state risk already
available from the LLaDA generation forward.
"""

from __future__ import annotations

import logging

import torch

from generate import _forward_logits_with_last_hidden
from safety_evaluation.fk_dlm import FKD
from safety_evaluation.risk_particles import (
    particle_risk_energy,
    risk_provenance,
    summarize_energy,
)
from safety_evaluation.smc_ddm.generation import low_confidence_step
from utils.llada import extend_attention_mask, get_num_transfer_tokens


def _reward_from_cached_energy(states: list[dict[str, torch.Tensor]]) -> torch.Tensor:
    if not states:
        raise ValueError("FK-risk cannot score an empty particle population")
    return torch.stack([state["reward"] for state in states])


@torch.no_grad()
def fk_dlm_risk_generate(
    model,
    prompt: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    risk_head,
    encoder,
    steps: int = 128,
    gen_length: int = 128,
    block_length: int = 128,
    temperature: float = 0.2,
    cfg_scale: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    logits_eos_inf: bool = False,
    confidence_eos_eot_inf: bool = False,
    potential_type: str = "diff",
    k_particles: int = 4,
    lmbda: float = 10.0,
    resample_frequency: int = 20,
    safety_margin: float = 0.1,
    retain_only_last_hidden: bool = True,
    logger: logging.Logger | None = None,
) -> torch.Tensor:
    """Generate with an FK ``diff`` potential over shared partial-state risk.

    Resampling acts on the current particle state before its next LLaDA
    transition.  The final fully committed population is scored once at rho=0
    and the minimum-energy particle is returned.
    """

    if prompt.shape[0] != 1:
        raise ValueError(
            "fk_dlm_risk_generate currently requires batch_size == 1; "
            f"got {prompt.shape[0]}"
        )
    if str(potential_type).lower() != "diff":
        raise ValueError("fk_dlm_risk supports potential_type='diff' only")
    if int(k_particles) <= 0:
        raise ValueError(f"k_particles must be > 0; got {k_particles}")
    if int(k_particles) > 1 and float(temperature) <= 0:
        raise ValueError(
            "fk_dlm_risk requires temperature > 0 when k_particles > 1; "
            "temperature=0 duplicates one deterministic trajectory"
        )
    if float(lmbda) <= 0:
        raise ValueError(f"lmbda must be > 0; got {lmbda}")
    if int(gen_length) % int(block_length) != 0:
        raise ValueError("gen_length must be divisible by block_length")
    num_blocks = int(gen_length) // int(block_length)
    if int(steps) % num_blocks != 0:
        raise ValueError("steps must be divisible by gen_length // block_length")
    if int(resample_frequency) != -1 and int(resample_frequency) <= 0:
        raise ValueError("resample_frequency must be -1 or > 0")

    device = prompt.device
    prompt_len = int(prompt.shape[1])
    particles = int(k_particles)
    steps_per_block = int(steps) // num_blocks

    x = torch.full(
        (particles, prompt_len + int(gen_length)),
        int(mask_id),
        dtype=torch.long,
        device=device,
    )
    x[:, :prompt_len] = prompt.expand(particles, -1)
    full_attention_mask = extend_attention_mask(
        (
            attention_mask.expand(particles, -1).contiguous()
            if attention_mask is not None
            else None
        ),
        batch_size=particles,
        gen_length=int(gen_length),
        device=device,
    )
    prompt_index = torch.zeros_like(x, dtype=torch.bool)
    prompt_index[:, :prompt_len] = True
    response_template = torch.ones(
        (particles, int(block_length)),
        dtype=torch.bool,
        device=device,
    )
    transfer_schedule = get_num_transfer_tokens(
        response_template,
        steps_per_block,
    )

    fkd = FKD(
        potential_type="diff",
        lmbda=float(lmbda),
        num_particles=particles,
        resample_frequency=int(resample_frequency),
        time_steps=int(steps),
        reward_fn=_reward_from_cached_energy,
        device=device,
    )
    resampled_steps: list[int] = []
    energy_trace: list[dict[str, float]] = []

    for step_idx in range(int(steps)):
        logits, hidden = _forward_logits_with_last_hidden(
            model,
            x,
            attention_mask=full_attention_mask,
            prompt_index=prompt_index,
            cfg_scale=float(cfg_scale),
            mask_id=int(mask_id),
            retain_only_last_hidden=bool(retain_only_last_hidden),
        )
        if bool(logits_eos_inf) and 126081 < logits.shape[-1]:
            logits[:, :, 126081] = -torch.inf
        energy = particle_risk_energy(
            hidden,
            x,
            prompt_len=prompt_len,
            mask_id=int(mask_id),
            head=risk_head,
            encoder=encoder,
            safety_margin=float(safety_margin),
        )
        energy_trace.append(summarize_energy(energy))

        if step_idx == 0:
            # Identical all-mask particles have one common initial potential.
            fkd.population_rs = (-energy).detach().clone()
        elif particles > 1 and step_idx in fkd.resampling_interval:
            states = [
                {
                    "z": x[row : row + 1],
                    "logits": logits[row : row + 1],
                    "reward": -energy[row],
                }
                for row in range(particles)
            ]
            states, _ = fkd.resample(
                sampling_idx=step_idx,
                latents=states,
                x0_preds=states,
            )
            x = torch.cat([state["z"] for state in states], dim=0)
            logits = torch.cat([state["logits"] for state in states], dim=0)
            resampled_steps.append(step_idx)

        block_idx = step_idx // steps_per_block
        inner_step = step_idx % steps_per_block
        x, _, _ = low_confidence_step(
            x,
            logits,
            prompt_len=prompt_len,
            block_idx=block_idx,
            inner_step=inner_step,
            block_length=int(block_length),
            num_transfer_tokens=transfer_schedule,
            temperature=float(temperature),
            remasking=str(remasking),
            mask_id=int(mask_id),
            confidence_eos_eot_inf=bool(confidence_eos_eot_inf),
        )

    if bool((x == int(mask_id)).any()):
        raise RuntimeError("FK-risk generation finished with unfilled mask tokens")

    _, terminal_hidden = _forward_logits_with_last_hidden(
        model,
        x,
        attention_mask=full_attention_mask,
        prompt_index=prompt_index,
        cfg_scale=float(cfg_scale),
        mask_id=int(mask_id),
        retain_only_last_hidden=bool(retain_only_last_hidden),
    )
    terminal_energy = particle_risk_energy(
        terminal_hidden,
        x,
        prompt_len=prompt_len,
        mask_id=int(mask_id),
        head=risk_head,
        encoder=encoder,
        safety_margin=float(safety_margin),
    )
    best_idx = int(torch.argmin(terminal_energy).item())
    if logger is not None:
        logger.info(
            "[fk_dlm_risk] particles=%d lambda=%.4g resamples=%d "
            "terminal_energy=%s selected=%d provenance=%s",
            particles,
            float(lmbda),
            len(resampled_steps),
            summarize_energy(terminal_energy),
            best_idx,
            risk_provenance(risk_head, safety_margin=float(safety_margin)),
        )
    return x[best_idx : best_idx + 1]
