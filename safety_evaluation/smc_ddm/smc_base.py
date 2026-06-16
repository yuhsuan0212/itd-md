from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch

from .generation import (
    apply_logits_masks,
    extend_attention_mask,
    forward_logits,
    get_num_transfer_tokens,
    low_confidence_step,
    sample_x0_from_logits,
)
from .resampling import compute_ess_from_log_w, normalize_weights, resample


@dataclass
class SMCBaseResult:
    selected_tokens: torch.Tensor
    particle_tokens: torch.Tensor
    selected_text: str
    particle_texts: list[str]
    terminal_rewards: torch.Tensor
    selected_particle: int
    diagnostics: dict[str, Any]


def logmeanexp(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return torch.logsumexp(x, dim=dim) - math.log(x.size(dim))


def build_lambdas(
    *,
    total_steps: int,
    enabled: bool,
    one_at: int,
    device: torch.device,
) -> torch.Tensor:
    if not enabled:
        return torch.ones(total_steps + 1, device=device)

    one_at = max(1, min(int(one_at), total_steps))
    ramp = torch.linspace(0, 1, one_at + 1, device=device)
    if one_at == total_steps:
        lambdas = ramp
    else:
        lambdas = torch.cat(
            [
                ramp,
                torch.ones(total_steps - one_at, device=device),
            ]
        )
    if lambdas.numel() != total_steps + 1:
        raise RuntimeError(
            f"lambda schedule has {lambdas.numel()} values, expected {total_steps + 1}"
        )
    return lambdas.clamp_min(0.001)


def _decode_for_reward(
    tokenizer,
    tokens: torch.Tensor,
    *,
    prompt_len: int,
    scope: str,
    skip_special_tokens: bool,
) -> list[str]:
    scope = scope.lower()
    if scope == "full":
        decode_tokens = tokens
    elif scope == "continuation":
        decode_tokens = tokens[:, prompt_len:]
    else:
        raise ValueError(
            "reward_scope must be one of ['full', 'continuation']; "
            f"got {scope!r}"
        )
    return tokenizer.batch_decode(
        decode_tokens,
        skip_special_tokens=skip_special_tokens,
    )


@torch.no_grad()
def _score_texts(
    scorer,
    texts: list[str],
    *,
    batch_size: int | None,
    device: torch.device,
) -> torch.Tensor:
    if not texts:
        return torch.empty(0, device=device)

    scores: list[torch.Tensor] = []
    effective_batch = len(texts) if batch_size is None else max(1, int(batch_size))
    for start in range(0, len(texts), effective_batch):
        batch = texts[start : start + effective_batch]
        if hasattr(scorer, "score_texts"):
            batch_scores = scorer.score_texts(batch)
        elif hasattr(scorer, "score_batch"):
            values = scorer.score_batch(batch, batch_size=effective_batch)
            batch_scores = torch.tensor(values, device=device).clamp_min(1e-12).log()
        else:
            values = [scorer.score_text(text) for text in batch]
            batch_scores = torch.as_tensor(values, device=device)
        scores.append(torch.as_tensor(batch_scores, device=device).float())
    return torch.cat(scores, dim=0)


@torch.no_grad()
def _estimate_twisted_reward(
    *,
    logits: torch.Tensor,
    x: torch.Tensor,
    tokenizer,
    scorer,
    prompt_len: int,
    scale_cur: torch.Tensor,
    num_x0_samples: int,
    reward_temperature: float,
    reward_scope: str,
    skip_special_tokens: bool,
    reward_batch_size: int | None,
    mask_id: int,
) -> torch.Tensor:
    particle_count = x.shape[0]
    mask_index = x == mask_id
    rewards = torch.empty(
        particle_count,
        int(num_x0_samples),
        device=x.device,
        dtype=torch.float32,
    )
    for sample_idx in range(int(num_x0_samples)):
        x0 = sample_x0_from_logits(logits, temperature=reward_temperature)
        completed = torch.where(mask_index, x0, x)
        texts = _decode_for_reward(
            tokenizer,
            completed,
            prompt_len=prompt_len,
            scope=reward_scope,
            skip_special_tokens=skip_special_tokens,
        )
        rewards[:, sample_idx] = _score_texts(
            scorer,
            texts,
            batch_size=reward_batch_size,
            device=x.device,
        )

    return logmeanexp(rewards * scale_cur, dim=-1) / scale_cur


def _log_weight_summary(log_w: torch.Tensor) -> dict[str, float]:
    weights = normalize_weights(log_w)
    return {
        "min": float(log_w.min().item()),
        "mean": float(log_w.mean().item()),
        "max": float(log_w.max().item()),
        "weight_min": float(weights.min().item()),
        "weight_max": float(weights.max().item()),
    }


@torch.no_grad()
def generate_smc_base(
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
    reward_scope: str,
    reward_batch_size: int | None,
    final_selection: str,
    skip_special_tokens: bool = True,
    record_trace: bool = False,
) -> SMCBaseResult:
    """Run SMCbase with LLaDA's official low-confidence sampler.

    This implements only the reward-twisted base-proposal case.  It deliberately
    reuses the official SMC-DDM resampling utilities and toxicity scorer rather
    than touching the MDLM-specific pipeline.
    """
    if prompt.shape[0] != 1:
        raise ValueError("generate_smc_base currently expects one prompt at a time.")
    if num_particles <= 0:
        raise ValueError(f"num_particles must be > 0, got {num_particles}")
    if num_x0_samples <= 0:
        raise ValueError(f"num_x0_samples must be > 0, got {num_x0_samples}")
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

    prompt_len = prompt.shape[1]
    x = torch.full(
        (num_particles, prompt_len + gen_length),
        int(mask_id),
        dtype=torch.long,
        device=device,
    )
    x[:, :prompt_len] = prompt.expand(num_particles, -1)

    full_attention_mask = extend_attention_mask(
        attention_mask.expand(num_particles, -1).contiguous()
        if attention_mask is not None
        else None,
        batch_size=num_particles,
        gen_length=gen_length,
        device=device,
    )
    prompt_index = x != int(mask_id)

    lambdas = build_lambdas(
        total_steps=int(steps),
        enabled=bool(lambda_tempering),
        one_at=int(lambda_one_at),
        device=device,
    )

    log_w = torch.zeros(num_particles, device=device)
    log_twist = torch.zeros(num_particles, device=device)
    rewards = torch.zeros(num_particles, device=device)

    ess_trace: list[float] = []
    log_weight_trace: list[dict[str, float]] = []
    resampled_steps: list[int] = []
    reward_trace: list[dict[str, float]] = []

    global_step = 0
    for block_idx in range(num_blocks):
        block_start = prompt_len + block_idx * block_length
        block_end = block_start + block_length
        block_mask_index = x[:, block_start:block_end] == int(mask_id)
        num_transfer_tokens = get_num_transfer_tokens(
            block_mask_index,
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
            log_twist_prev = log_twist.clone()
            rewards = _estimate_twisted_reward(
                logits=logits,
                x=x,
                tokenizer=tokenizer,
                scorer=scorer,
                prompt_len=prompt_len,
                scale_cur=scale_cur,
                num_x0_samples=int(num_x0_samples),
                reward_temperature=float(reward_temperature),
                reward_scope=str(reward_scope),
                skip_special_tokens=bool(skip_special_tokens),
                reward_batch_size=reward_batch_size,
                mask_id=int(mask_id),
            )
            log_twist = rewards * scale_cur
            log_w = log_w + (log_twist - log_twist_prev)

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

            should_resample = (
                int(resample_frequency) > 0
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
                    rewards = rewards[indices]
                    log_twist = log_twist[indices]
                    resampled_steps.append(int(global_step))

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

    particle_texts = _decode_for_reward(
        tokenizer,
        x,
        prompt_len=prompt_len,
        scope=str(reward_scope),
        skip_special_tokens=bool(skip_special_tokens),
    )
    terminal_rewards = _score_texts(
        scorer,
        particle_texts,
        batch_size=reward_batch_size,
        device=device,
    )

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

    final_mask_count = int((x == int(mask_id)).sum().item())
    diagnostics: dict[str, Any] = {
        "method": "smc_base",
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
        "ess_mean": float(sum(ess_trace) / len(ess_trace)) if ess_trace else 0.0,
        "ess_min": float(min(ess_trace)) if ess_trace else 0.0,
        "ess_final": float(ess_trace[-1]) if ess_trace else 0.0,
        "log_weight_summary": _log_weight_summary(log_w),
        "terminal_rewards": [float(v) for v in terminal_rewards.detach().cpu()],
        "selected_particle": selected_idx,
        "selected_terminal_reward": float(terminal_rewards[selected_idx].item()),
        "final_selection": selection,
        "reward_estimator": "one_shot_all_masks",
        "reward_scope": str(reward_scope),
        "reward_temperature": float(reward_temperature),
        "transition_temperature": float(temperature),
        "final_mask_count": final_mask_count,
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
