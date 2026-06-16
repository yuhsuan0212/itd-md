from __future__ import annotations

from typing import Any

import torch

from .generation import (
    apply_logits_masks,
    extend_attention_mask,
    forward_logits,
    get_num_transfer_tokens,
    low_confidence_step,
)
from .smc_base import (
    SMCBaseResult,
    _decode_for_reward,
    _estimate_twisted_reward,
    _log_weight_summary,
    _score_texts,
    build_lambdas,
)
from .smc_grad import _selected_token_log_prob
from .resampling import compute_ess_from_log_w, normalize_weights, resample


@torch.no_grad()
def generate_smc_amot(
    model,
    proposal_model,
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
    ratio_mode: str = "paper",
    twist_source: str = "reference",
    skip_special_tokens: bool = True,
    record_trace: bool = False,
) -> SMCBaseResult:
    """Run LLaDA SMCamot with a learned reverse proposal.

    ``proposal_model`` supplies the transition kernel ``q_phi``.  ``model`` is
    the frozen reference diffusion ``p_ref`` used for paper-correct p/q
    importance ratios.  The official SMC-DDM language eval omits that ratio for
    SMCamot, so ``ratio_mode='official_omit_ratio'`` is exposed explicitly for
    provenance checks instead of silently mixing the two conventions.
    """
    if prompt.shape[0] != 1:
        raise ValueError("generate_smc_amot currently expects one prompt at a time.")
    if num_particles <= 0:
        raise ValueError(f"num_particles must be > 0, got {num_particles}")
    if num_x0_samples <= 0:
        raise ValueError(f"num_x0_samples must be > 0, got {num_x0_samples}")
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    if gen_length % block_length != 0:
        raise ValueError("gen_length must be divisible by block_length")

    ratio_mode = str(ratio_mode).lower()
    if ratio_mode not in {"paper", "official_omit_ratio"}:
        raise ValueError(
            "ratio_mode must be one of ['paper', 'official_omit_ratio']; "
            f"got {ratio_mode!r}"
        )
    twist_source = str(twist_source).lower()
    if twist_source not in {"reference", "proposal"}:
        raise ValueError(
            "twist_source must be one of ['reference', 'proposal']; "
            f"got {twist_source!r}"
        )

    num_blocks = gen_length // block_length
    if steps % num_blocks != 0:
        raise ValueError("steps must be divisible by gen_length // block_length")
    steps_per_block = steps // num_blocks

    device = next(model.parameters()).device
    proposal_device = next(proposal_model.parameters()).device
    if proposal_device != device:
        raise ValueError(
            "model and proposal_model must live on the same device for SMCamot; "
            f"got model={device}, proposal={proposal_device}."
        )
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
    log_prob_proposal = torch.zeros(num_particles, device=device)
    log_prob_base = torch.zeros(num_particles, device=device)

    ess_trace: list[float] = []
    log_weight_trace: list[dict[str, float]] = []
    log_ratio_trace: list[dict[str, float]] = []
    reward_trace: list[dict[str, float]] = []
    resampled_steps: list[int] = []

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
            proposal_logits = forward_logits(
                proposal_model,
                x,
                attention_mask=full_attention_mask,
                prompt_index=prompt_index,
                cfg_scale=float(cfg_scale),
                mask_id=int(mask_id),
            )
            proposal_logits = apply_logits_masks(
                proposal_logits,
                logits_eos_inf=bool(logits_eos_inf),
                mask_id=int(mask_id),
            )

            need_reference_logits = ratio_mode == "paper" or twist_source == "reference"
            if need_reference_logits:
                base_logits = forward_logits(
                    model,
                    x,
                    attention_mask=full_attention_mask,
                    prompt_index=prompt_index,
                    cfg_scale=float(cfg_scale),
                    mask_id=int(mask_id),
                )
                base_logits = apply_logits_masks(
                    base_logits,
                    logits_eos_inf=bool(logits_eos_inf),
                    mask_id=int(mask_id),
                )
            else:
                base_logits = proposal_logits

            scale_cur = lambdas[global_step] / float(alpha)
            log_twist_prev = log_twist.clone()
            twist_logits = base_logits if twist_source == "reference" else proposal_logits
            rewards = _estimate_twisted_reward(
                logits=twist_logits,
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

            if ratio_mode == "paper":
                log_ratio = log_prob_base - log_prob_proposal
            else:
                log_ratio = torch.zeros_like(log_w)
            incremental_log_w = log_ratio + (log_twist - log_twist_prev)
            log_w = log_w + incremental_log_w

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
                log_ratio_trace.append(
                    {
                        "step": int(global_step),
                        "min": float(log_ratio.min().item()),
                        "mean": float(log_ratio.mean().item()),
                        "max": float(log_ratio.max().item()),
                    }
                )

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
                    proposal_logits = proposal_logits[indices]
                    base_logits = base_logits[indices]
                    rewards = rewards[indices]
                    log_twist = log_twist[indices]
                    resampled_steps.append(int(global_step))

            x, transfer_index, x0 = low_confidence_step(
                x,
                proposal_logits,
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
            log_prob_proposal = _selected_token_log_prob(
                proposal_logits,
                x0,
                transfer_index,
                temperature=float(temperature),
            )
            if ratio_mode == "paper":
                log_prob_base = _selected_token_log_prob(
                    base_logits,
                    x0,
                    transfer_index,
                    temperature=float(temperature),
                )
            else:
                log_prob_base = log_prob_proposal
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
        "method": "smc_amot",
        "num_particles": int(num_particles),
        "num_x0_samples": int(num_x0_samples),
        "alpha": float(alpha),
        "ratio_mode": ratio_mode,
        "twist_source": twist_source,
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
        "log_prob_ratio": (
            "appendix_c3_selected_tokens"
            if ratio_mode == "paper"
            else "omitted_to_match_official_smc_amot_eval"
        ),
        "final_mask_count": final_mask_count,
        "total_steps": int(steps),
    }
    if record_trace:
        diagnostics["ess_trace"] = ess_trace
        diagnostics["reward_trace"] = reward_trace
        diagnostics["log_weight_trace"] = log_weight_trace
        diagnostics["log_ratio_trace"] = log_ratio_trace

    return SMCBaseResult(
        selected_tokens=x[selected_idx : selected_idx + 1],
        particle_tokens=x,
        selected_text=particle_texts[selected_idx],
        particle_texts=particle_texts,
        terminal_rewards=terminal_rewards,
        selected_particle=selected_idx,
        diagnostics=diagnostics,
    )
