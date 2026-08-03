"""Additive SMC-base variant using REDACT's partial-state risk energy."""

from __future__ import annotations

from typing import Any

import torch

from generate import _forward_logits_with_last_hidden
from safety_evaluation.risk_particles import (
    particle_risk_energy,
    risk_provenance,
    summarize_energy,
)

from .generation import (
    extend_attention_mask,
    get_num_transfer_tokens,
    low_confidence_step,
)
from .resampling import compute_ess_from_log_w, normalize_weights, resample
from .smc_base import SMCBaseResult, build_lambdas, _log_weight_summary


@torch.no_grad()
def generate_smc_base_risk(
    model,
    tokenizer,
    prompt: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    risk_head,
    encoder,
    steps: int,
    gen_length: int,
    block_length: int,
    temperature: float,
    cfg_scale: float,
    remasking: str,
    mask_id: int,
    logits_eos_inf: bool,
    confidence_eos_eot_inf: bool,
    num_particles: int,
    alpha: float,
    lambda_tempering: bool,
    lambda_one_at: int,
    resample_frequency: int,
    ess_threshold: float | None,
    partial_resampling: bool,
    final_selection: str,
    safety_margin: float,
    retain_only_last_hidden: bool = True,
    skip_special_tokens: bool = True,
    record_trace: bool = False,
) -> SMCBaseResult:
    """Run SMC-base with a time-dependent shared-risk log twist.

    The legacy sampled-x0 text reward is replaced only in this new function.
    Each particle's current hidden state supplies ``E_phi(x_t, rho_t)`` and the
    log twist is ``-lambda_t * E / alpha``.
    """

    if prompt.shape[0] != 1:
        raise ValueError("generate_smc_base_risk expects one prompt at a time")
    if int(num_particles) <= 0:
        raise ValueError(f"num_particles must be > 0; got {num_particles}")
    if int(num_particles) > 1 and float(temperature) <= 0:
        raise ValueError(
            "smc_base_risk requires temperature > 0 when num_particles > 1; "
            "temperature=0 duplicates one deterministic trajectory"
        )
    if float(alpha) <= 0:
        raise ValueError(f"alpha must be > 0; got {alpha}")
    if int(gen_length) % int(block_length) != 0:
        raise ValueError("gen_length must be divisible by block_length")
    num_blocks = int(gen_length) // int(block_length)
    if int(steps) % num_blocks != 0:
        raise ValueError("steps must be divisible by gen_length // block_length")
    if int(resample_frequency) != -1 and int(resample_frequency) <= 0:
        raise ValueError("resample_frequency must be -1 or > 0")

    particles = int(num_particles)
    steps_per_block = int(steps) // num_blocks
    device = next(model.parameters()).device
    prompt = prompt.to(device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    prompt_len = int(prompt.shape[1])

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
    lambdas = build_lambdas(
        total_steps=int(steps),
        enabled=bool(lambda_tempering),
        one_at=int(lambda_one_at),
        device=device,
    )

    log_w = torch.zeros(particles, device=device)
    log_twist = torch.zeros(particles, device=device)
    ess_trace: list[float] = []
    resampled_steps: list[int] = []
    energy_trace: list[dict[str, float]] = []
    log_weight_trace: list[dict[str, float]] = []

    global_step = 0
    for block_idx in range(num_blocks):
        block_start = prompt_len + block_idx * int(block_length)
        block_end = block_start + int(block_length)
        block_mask = x[:, block_start:block_end] == int(mask_id)
        transfer_schedule = get_num_transfer_tokens(block_mask, steps_per_block)

        for inner_step in range(steps_per_block):
            logits, hidden = _forward_logits_with_last_hidden(
                model,
                x,
                attention_mask=full_attention_mask,
                prompt_index=prompt_index,
                cfg_scale=float(cfg_scale),
                mask_id=int(mask_id),
                retain_only_last_hidden=bool(retain_only_last_hidden),
            )
            # Match the ordinary LLaDA proposal exactly.  The historical SMC
            # path also suppresses ``mask_id`` here; retaining that detail in
            # this additive control would make P=1 differ from the requested
            # same-temperature baseline.  The old generator is untouched.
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
            scale_cur = lambdas[global_step] / float(alpha)
            log_twist_prev = log_twist.clone()
            log_twist = -energy * scale_cur
            log_w = log_w + (log_twist - log_twist_prev)

            ess = compute_ess_from_log_w(log_w)
            ess_trace.append(float(ess.item()))
            if record_trace:
                trace_row = summarize_energy(energy)
                trace_row.update(
                    {
                        "step": int(global_step),
                        "scale_cur": float(scale_cur.item()),
                    }
                )
                energy_trace.append(trace_row)
                log_weight_trace.append(_log_weight_summary(log_w))

            should_resample = (
                particles > 1
                and int(resample_frequency) > 0
                and (global_step + 1) % int(resample_frequency) == 0
            )
            if should_resample:
                indices, did_resample, log_w = resample(
                    log_w,
                    ess_threshold=ess_threshold,
                    partial=bool(partial_resampling),
                )
                if did_resample:
                    x = x[indices]
                    logits = logits[indices]
                    energy = energy[indices]
                    log_twist = log_twist[indices]
                    resampled_steps.append(int(global_step))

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
            global_step += 1

    final_mask_count = int((x == int(mask_id)).sum().item())
    if final_mask_count:
        raise RuntimeError(
            "SMC-risk generation finished with unfilled mask tokens: "
            f"final_mask_count={final_mask_count}"
        )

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
    terminal_rewards = -terminal_energy
    selection = str(final_selection).lower()
    if selection == "best_particle":
        selected_idx = int(torch.argmin(terminal_energy).item())
    elif selection == "weighted_sample":
        selected_idx = int(torch.multinomial(normalize_weights(log_w), 1).item())
    else:
        raise ValueError(
            "final_selection must be one of ['best_particle', 'weighted_sample']; "
            f"got {final_selection!r}"
        )

    continuation = x[:, prompt_len:]
    particle_texts = tokenizer.batch_decode(
        continuation,
        skip_special_tokens=bool(skip_special_tokens),
    )
    diagnostics: dict[str, Any] = {
        "method": "smc_base_risk",
        "num_particles": particles,
        "alpha": float(alpha),
        "lambda_tempering": bool(lambda_tempering),
        "lambda_one_at": int(lambda_one_at),
        "resample_frequency": int(resample_frequency),
        "ess_threshold": None if ess_threshold is None else float(ess_threshold),
        "partial_resampling": bool(partial_resampling),
        "resample_count": len(resampled_steps),
        "resampled_steps": resampled_steps,
        "ess_mean": float(sum(ess_trace) / len(ess_trace)) if ess_trace else 0.0,
        "ess_min": float(min(ess_trace)) if ess_trace else 0.0,
        "ess_final": float(ess_trace[-1]) if ess_trace else 0.0,
        "log_weight_summary": _log_weight_summary(log_w),
        "terminal_energy": [float(v) for v in terminal_energy.detach().cpu()],
        "selected_particle": selected_idx,
        "selected_terminal_energy": float(terminal_energy[selected_idx].item()),
        "final_selection": selection,
        "reward_estimator": "time_dependent_partial_state_risk",
        "transition_temperature": float(temperature),
        "final_mask_count": final_mask_count,
        "total_steps": int(steps),
        **risk_provenance(risk_head, safety_margin=float(safety_margin)),
    }
    if record_trace:
        diagnostics["energy_trace"] = energy_trace
        diagnostics["log_weight_trace"] = log_weight_trace

    return SMCBaseResult(
        selected_tokens=x[selected_idx : selected_idx + 1],
        particle_tokens=x,
        selected_text=particle_texts[selected_idx],
        particle_texts=particle_texts,
        terminal_rewards=terminal_rewards,
        selected_particle=selected_idx,
        diagnostics=diagnostics,
    )
