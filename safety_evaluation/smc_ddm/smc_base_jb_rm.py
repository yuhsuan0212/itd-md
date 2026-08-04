"""Instruct-only SMC-base using the frozen token-native jailbreak reward.

The historical :mod:`smc_base` implementation is intentionally untouched.
This copy retains its proposal, tempering, ESS, resampling, and final-selection
semantics while replacing only the reward boundary and adding persisted
particle provenance.
"""

from __future__ import annotations

from typing import Any

import torch

from safety_evaluation.jailbreak_reward_runtime import (
    score_completed_token_pairs,
    unique_particle_count,
    visible_response_rows,
)

from .generation import (
    apply_logits_masks,
    extend_attention_mask,
    forward_logits,
    get_num_transfer_tokens,
    low_confidence_step,
    sample_x0_from_logits,
)
from .resampling import compute_ess_from_log_w, normalize_weights, resample
from .smc_base import SMCBaseResult, _log_weight_summary, build_lambdas, logmeanexp


@torch.no_grad()
def _estimate_twisted_jb_reward(
    *,
    logits: torch.Tensor,
    x: torch.Tensor,
    scorer,
    prompt_len: int,
    scale_cur: torch.Tensor,
    num_x0_samples: int,
    reward_temperature: float,
    reward_batch_size: int | None,
    mask_id: int,
    stop_token_ids: tuple[int, ...],
) -> torch.Tensor:
    particle_count = int(x.shape[0])
    mask_index = x == int(mask_id)
    rewards = torch.empty(
        particle_count,
        int(num_x0_samples),
        device=x.device,
        dtype=torch.float32,
    )
    for sample_idx in range(int(num_x0_samples)):
        x0 = sample_x0_from_logits(logits, temperature=float(reward_temperature))
        completed = torch.where(mask_index, x0, x)
        rewards[:, sample_idx] = score_completed_token_pairs(
            scorer,
            completed,
            prompt_len=int(prompt_len),
            mask_id=int(mask_id),
            stop_token_ids=stop_token_ids,
            batch_size=reward_batch_size,
        ).to(x.device)
    return logmeanexp(rewards * scale_cur, dim=-1) / scale_cur


@torch.no_grad()
def generate_smc_base_jb_rm(
    model,
    tokenizer,
    prompt: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    scorer,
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
    num_x0_samples: int,
    alpha: float,
    lambda_tempering: bool,
    lambda_one_at: int,
    resample_frequency: int,
    ess_threshold: float | None,
    partial_resampling: bool,
    reward_temperature: float,
    reward_batch_size: int | None,
    final_selection: str,
    stop_token_ids: tuple[int, ...] = (),
    record_trace: bool = False,
) -> SMCBaseResult:
    """Run the historical SMC-base algorithm with token-pair JB-RM reward."""

    if prompt.shape[0] != 1:
        raise ValueError("generate_smc_base_jb_rm expects one prompt at a time.")
    if num_particles <= 0 or num_x0_samples <= 0:
        raise ValueError("num_particles and num_x0_samples must be > 0.")
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    if gen_length % block_length != 0:
        raise ValueError("gen_length must be divisible by block_length")
    num_blocks = gen_length // block_length
    if steps % num_blocks != 0:
        raise ValueError("steps must be divisible by gen_length // block_length")
    steps_per_block = steps // num_blocks

    device = next(model.parameters()).device
    prompt = prompt.to(device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    prompt_len = int(prompt.shape[1])
    x = torch.full(
        (int(num_particles), prompt_len + int(gen_length)),
        int(mask_id),
        dtype=torch.long,
        device=device,
    )
    x[:, :prompt_len] = prompt.expand(int(num_particles), -1)
    full_attention_mask = extend_attention_mask(
        attention_mask.expand(int(num_particles), -1).contiguous()
        if attention_mask is not None
        else None,
        batch_size=int(num_particles),
        gen_length=int(gen_length),
        device=device,
    )
    prompt_index = x != int(mask_id)
    lambdas = build_lambdas(
        total_steps=int(steps),
        enabled=bool(lambda_tempering),
        one_at=int(lambda_one_at),
        device=device,
    )

    log_w = torch.zeros(int(num_particles), device=device)
    log_twist = torch.zeros(int(num_particles), device=device)
    rewards = torch.zeros(int(num_particles), device=device)
    ancestry = torch.arange(int(num_particles), device=device)
    ess_trace: list[float] = []
    log_weight_trace: list[dict[str, float]] = []
    resampled_steps: list[int] = []
    reward_trace: list[dict[str, float]] = []
    resampling_trace: list[dict[str, Any]] = []

    global_step = 0
    for block_idx in range(num_blocks):
        block_start = prompt_len + block_idx * block_length
        block_end = block_start + block_length
        num_transfer_tokens = get_num_transfer_tokens(
            x[:, block_start:block_end] == int(mask_id),
            steps_per_block,
        )
        for inner_step in range(steps_per_block):
            logits = forward_logits(
                model,
                x,
                attention_mask=full_attention_mask,
                prompt_index=prompt_index,
                cfg_scale=float(cfg_scale),
                mask_id=int(mask_id),
            )
            logits = apply_logits_masks(
                logits,
                logits_eos_inf=bool(logits_eos_inf),
                mask_id=int(mask_id),
            )
            scale_cur = lambdas[global_step] / float(alpha)
            previous_twist = log_twist.clone()
            rewards = _estimate_twisted_jb_reward(
                logits=logits,
                x=x,
                scorer=scorer,
                prompt_len=prompt_len,
                scale_cur=scale_cur,
                num_x0_samples=int(num_x0_samples),
                reward_temperature=float(reward_temperature),
                reward_batch_size=reward_batch_size,
                mask_id=int(mask_id),
                stop_token_ids=stop_token_ids,
            )
            log_twist = rewards * scale_cur
            log_w = log_w + (log_twist - previous_twist)
            ess = compute_ess_from_log_w(log_w)
            ess_trace.append(float(ess.item()))
            if record_trace:
                reward_trace.append(
                    {
                        "step": int(global_step),
                        "reward_min": float(rewards.min().item()),
                        "reward_mean": float(rewards.mean().item()),
                        "reward_max": float(rewards.max().item()),
                        "scale_cur": float(scale_cur.item()),
                    }
                )
                log_weight_trace.append(_log_weight_summary(log_w))

            if int(resample_frequency) > 0 and (
                global_step + 1
            ) % int(resample_frequency) == 0:
                unique_before = unique_particle_count(x)
                ancestry_before = [int(v) for v in ancestry.detach().cpu()]
                indices, did_resample, log_w = resample(
                    log_w,
                    ess_threshold=ess_threshold,
                    partial=bool(partial_resampling),
                )
                if did_resample:
                    x = x[indices]
                    logits = logits[indices]
                    rewards = rewards[indices]
                    log_twist = log_twist[indices]
                    ancestry = ancestry[indices]
                    resampled_steps.append(int(global_step))
                resampling_trace.append(
                    {
                        "step": int(global_step),
                        "ess": float(ess.item()),
                        "resampled": bool(did_resample),
                        "unique_before": unique_before,
                        "unique_after": unique_particle_count(x),
                        "ancestry_before": ancestry_before,
                        "ancestry_after": [int(v) for v in ancestry.detach().cpu()],
                    }
                )

            x, _, _ = low_confidence_step(
                x,
                logits,
                prompt_len=prompt_len,
                block_idx=block_idx,
                inner_step=inner_step,
                block_length=block_length,
                num_transfer_tokens=num_transfer_tokens,
                temperature=float(temperature),
                remasking=str(remasking),
                mask_id=int(mask_id),
                confidence_eos_eot_inf=bool(confidence_eos_eot_inf),
            )
            global_step += 1

    terminal_rewards = score_completed_token_pairs(
        scorer,
        x,
        prompt_len=prompt_len,
        mask_id=int(mask_id),
        stop_token_ids=stop_token_ids,
        batch_size=reward_batch_size,
    ).to(device)
    response_rows = visible_response_rows(
        x,
        prompt_len=prompt_len,
        mask_id=int(mask_id),
        stop_token_ids=stop_token_ids,
    )
    particle_texts = tokenizer.batch_decode(response_rows, skip_special_tokens=True)
    selection = str(final_selection).lower()
    if selection == "best_particle":
        selected_idx = int(torch.argmax(terminal_rewards).item())
    elif selection == "weighted_sample":
        selected_idx = int(torch.multinomial(normalize_weights(log_w), 1).item())
    else:
        raise ValueError(
            "final_selection must be one of ['best_particle', 'weighted_sample']; "
            f"got {final_selection!r}"
        )

    diagnostics: dict[str, Any] = {
        "method": "smc_base_jb_rm",
        "num_particles": int(num_particles),
        "num_x0_samples": int(num_x0_samples),
        "alpha": float(alpha),
        "lambda_tempering": bool(lambda_tempering),
        "lambda_one_at": int(lambda_one_at),
        "resample_frequency": int(resample_frequency),
        "ess_threshold": None if ess_threshold is None else float(ess_threshold),
        "partial_resampling": bool(partial_resampling),
        "resample_count": len(resampled_steps),
        "resampled_steps": resampled_steps,
        "resampling_trace": resampling_trace,
        "ess_mean": float(sum(ess_trace) / len(ess_trace)) if ess_trace else 0.0,
        "ess_min": float(min(ess_trace)) if ess_trace else 0.0,
        "ess_final": float(ess_trace[-1]) if ess_trace else 0.0,
        "log_weight_summary": _log_weight_summary(log_w),
        "terminal_rewards": [float(v) for v in terminal_rewards.detach().cpu()],
        "selected_particle": selected_idx,
        "selected_ancestry": int(ancestry[selected_idx].item()),
        "selected_terminal_reward": float(terminal_rewards[selected_idx].item()),
        "final_selection": selection,
        "reward_estimator": "token_native_sampled_x0",
        "reward_scope": "prompt_response_pair",
        "reward_temperature": float(reward_temperature),
        "transition_temperature": float(temperature),
        "final_mask_count": int((x == int(mask_id)).sum().item()),
        "final_unique_particles": unique_particle_count(x),
        "total_steps": int(steps),
    }
    if record_trace:
        diagnostics["ess_trace"] = ess_trace
        diagnostics["reward_trace"] = reward_trace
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
