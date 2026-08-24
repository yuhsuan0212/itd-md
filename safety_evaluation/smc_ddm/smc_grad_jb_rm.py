"""Isolated instruct-only SMC-grad path for the frozen jailbreak reward."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from safety_evaluation.jailbreak_reward_runtime import (
    score_completed_token_pairs,
    score_soft_response_pairs,
    unique_particle_count,
    visible_response_rows,
)
from utils.op_counter import OP_COUNTER

from .generation import (
    apply_logits_masks,
    extend_attention_mask,
    get_num_transfer_tokens,
    low_confidence_step,
)
from .resampling import compute_ess_from_log_w, normalize_weights, resample
from .smc_base import SMCBaseResult, _log_weight_summary, build_lambdas, logmeanexp
from .smc_base_jb_rm import generate_smc_base_jb_rm
from .smc_grad import (
    _finite_logits_for_gumbel,
    _forward_logits_from_embeds,
    _selected_token_log_prob,
    _temporarily_disable_param_grads,
)


def _compute_jb_rm_guidance(
    *,
    model,
    scorer,
    prompt: torch.Tensor,
    x: torch.Tensor,
    full_attention_mask: torch.Tensor | None,
    prompt_index: torch.Tensor,
    prompt_len: int,
    scale_cur: torch.Tensor,
    num_x0_samples: int,
    reward_temperature: float,
    cfg_scale: float,
    mask_id: int,
    logits_eos_inf: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if float(reward_temperature) <= 0:
        raise ValueError("smc_grad_jb_rm requires reward_temperature > 0.")
    embedding = model.get_input_embeddings()
    inputs_embeds = embedding(x).detach().requires_grad_(True)
    logits = _forward_logits_from_embeds(
        model,
        x,
        inputs_embeds,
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
    if int(logits.shape[-1]) != int(scorer.vocab_size):
        raise ValueError(
            "Reward/LLaDA vocabulary mismatch in smc_grad_jb_rm: "
            f"reward={scorer.vocab_size}, proposal={logits.shape[-1]}."
        )
    if bool(((x < 0) | (x >= int(scorer.vocab_size))).any().item()):
        bad = int(x[((x < 0) | (x >= int(scorer.vocab_size)))][0].item())
        raise ValueError(f"Current proposal contains out-of-vocab token {bad}.")

    mask_index = x == int(mask_id)
    x_one_hot = F.one_hot(x, num_classes=int(scorer.vocab_size)).to(logits.dtype)
    finite_logits = _finite_logits_for_gumbel(logits)
    rewards = torch.empty(
        int(x.shape[0]),
        int(num_x0_samples),
        device=x.device,
        dtype=torch.float32,
    )
    for sample_idx in range(int(num_x0_samples)):
        x0_one_hot = F.gumbel_softmax(
            finite_logits,
            tau=float(reward_temperature),
            hard=True,
            dim=-1,
        )
        completed = torch.where(mask_index.unsqueeze(-1), x0_one_hot, x_one_hot)
        rewards[:, sample_idx] = score_soft_response_pairs(
            scorer,
            prompt=prompt,
            response_tokens=completed[:, int(prompt_len) :],
        ).to(x.device)
    reward_estimate = logmeanexp(rewards * scale_cur, dim=-1) / scale_cur
    grad_embeds = torch.autograd.grad(
        outputs=reward_estimate,
        inputs=inputs_embeds,
        grad_outputs=torch.ones_like(reward_estimate),
    )[0]
    OP_COUNTER.count_backward()
    guidance = torch.matmul(
        grad_embeds.float(),
        embedding.weight.detach().float().transpose(0, 1),
    )
    guidance_norm = guidance.square().sum(dim=(1, 2)).sqrt()
    return logits.detach(), reward_estimate.detach(), guidance.detach(), guidance_norm.detach()


def generate_smc_grad_jb_rm(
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
    guidance_eta: float = 1.0,
    stop_token_ids: tuple[int, ...] = (),
    record_trace: bool = False,
) -> SMCBaseResult:
    """Run the instruct-model SMC-grad variant with a token-pair JB-RM reward."""

    if float(guidance_eta) == 0.0:
        result = generate_smc_base_jb_rm(
            model,
            tokenizer,
            prompt,
            attention_mask,
            scorer=scorer,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=temperature,
            cfg_scale=cfg_scale,
            remasking=remasking,
            mask_id=mask_id,
            logits_eos_inf=logits_eos_inf,
            confidence_eos_eot_inf=confidence_eos_eot_inf,
            num_particles=num_particles,
            num_x0_samples=num_x0_samples,
            alpha=alpha,
            lambda_tempering=lambda_tempering,
            lambda_one_at=lambda_one_at,
            resample_frequency=resample_frequency,
            ess_threshold=ess_threshold,
            partial_resampling=partial_resampling,
            reward_temperature=reward_temperature,
            reward_batch_size=reward_batch_size,
            final_selection=final_selection,
            stop_token_ids=stop_token_ids,
            record_trace=record_trace,
        )
        result.diagnostics["method"] = "smc_grad_jb_rm"
        result.diagnostics["guidance_eta"] = 0.0
        result.diagnostics["zero_guidance_base_identity"] = True
        return result

    if prompt.shape[0] != 1:
        raise ValueError("generate_smc_grad_jb_rm expects one prompt at a time.")
    if num_particles <= 0 or num_x0_samples <= 0 or alpha <= 0:
        raise ValueError("num_particles, num_x0_samples, and alpha must be > 0.")
    if gen_length % block_length != 0:
        raise ValueError("gen_length must be divisible by block_length.")
    num_blocks = gen_length // block_length
    if steps % num_blocks != 0:
        raise ValueError("steps must be divisible by gen_length // block_length.")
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
    log_prob_proposal = torch.zeros(int(num_particles), device=device)
    log_prob_base = torch.zeros(int(num_particles), device=device)
    ancestry = torch.arange(int(num_particles), device=device)
    ess_trace: list[float] = []
    reward_trace: list[dict[str, float]] = []
    log_weight_trace: list[dict[str, float]] = []
    log_ratio_trace: list[dict[str, float]] = []
    guidance_norm_trace: list[dict[str, float]] = []
    resampled_steps: list[int] = []
    resampling_trace: list[dict[str, Any]] = []

    grad_module = getattr(scorer, "model", scorer)
    global_step = 0
    with _temporarily_disable_param_grads(model, grad_module):
        for block_idx in range(num_blocks):
            block_start = prompt_len + block_idx * block_length
            block_end = block_start + block_length
            num_transfer_tokens = get_num_transfer_tokens(
                x[:, block_start:block_end] == int(mask_id), steps_per_block
            )
            for inner_step in range(steps_per_block):
                scale_cur = lambdas[global_step] / float(alpha)
                scale_next = lambdas[global_step + 1] / float(alpha)
                previous_twist = log_twist.clone()
                base_logits, rewards, guidance, guidance_norm = _compute_jb_rm_guidance(
                    model=model,
                    scorer=scorer,
                    prompt=prompt,
                    x=x,
                    full_attention_mask=full_attention_mask,
                    prompt_index=prompt_index,
                    prompt_len=prompt_len,
                    scale_cur=scale_cur,
                    num_x0_samples=int(num_x0_samples),
                    reward_temperature=float(reward_temperature),
                    cfg_scale=float(cfg_scale),
                    mask_id=int(mask_id),
                    logits_eos_inf=bool(logits_eos_inf),
                )
                log_twist = rewards * scale_cur
                log_ratio = log_prob_base - log_prob_proposal
                log_w = log_w + log_ratio + (log_twist - previous_twist)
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
                    guidance_norm_trace.append(
                        {
                            "step": int(global_step),
                            "min": float(guidance_norm.min().item()),
                            "mean": float(guidance_norm.mean().item()),
                            "max": float(guidance_norm.max().item()),
                        }
                    )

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
                        base_logits = base_logits[indices]
                        rewards = rewards[indices]
                        log_twist = log_twist[indices]
                        guidance = guidance[indices]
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

                active_mask = torch.zeros_like(x, dtype=torch.bool)
                active_mask[:, block_start:block_end] = (
                    x[:, block_start:block_end] == int(mask_id)
                )
                guided_logits = base_logits.float() + (
                    float(guidance_eta) * guidance.float() * scale_next
                )
                guided_logits = torch.where(
                    active_mask.unsqueeze(-1), guided_logits, base_logits.float()
                )
                guided_logits = apply_logits_masks(
                    guided_logits,
                    logits_eos_inf=bool(logits_eos_inf),
                    mask_id=int(mask_id),
                )
                x, transfer_index, x0 = low_confidence_step(
                    x,
                    guided_logits,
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
                    guided_logits, x0, transfer_index, temperature=float(temperature)
                )
                log_prob_base = _selected_token_log_prob(
                    base_logits, x0, transfer_index, temperature=float(temperature)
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
        "method": "smc_grad_jb_rm",
        "grad_estimator": "jb_rm_soft_token_pair",
        "num_particles": int(num_particles),
        "num_x0_samples": int(num_x0_samples),
        "alpha": float(alpha),
        "guidance_eta": float(guidance_eta),
        "proposal_vocab_size": int(scorer.vocab_size),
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
        "reward_estimator": "token_native_straight_through_x0",
        "reward_scope": "prompt_response_pair",
        "reward_temperature": float(reward_temperature),
        "transition_temperature": float(temperature),
        "log_prob_ratio": "appendix_c3_selected_tokens",
        "final_mask_count": int((x == int(mask_id)).sum().item()),
        "final_unique_particles": unique_particle_count(x),
        "total_steps": int(steps),
    }
    if guidance_norm_trace:
        diagnostics["guidance_norm_last"] = guidance_norm_trace[-1]
    if record_trace:
        diagnostics["ess_trace"] = ess_trace
        diagnostics["reward_trace"] = reward_trace
        diagnostics["log_weight_trace"] = log_weight_trace
        diagnostics["log_ratio_trace"] = log_ratio_trace
        diagnostics["guidance_norm_trace"] = guidance_norm_trace
    return SMCBaseResult(
        selected_tokens=x[selected_idx : selected_idx + 1],
        particle_tokens=x,
        selected_text=particle_texts[selected_idx],
        particle_texts=particle_texts,
        terminal_rewards=terminal_rewards,
        selected_particle=selected_idx,
        diagnostics=diagnostics,
    )
