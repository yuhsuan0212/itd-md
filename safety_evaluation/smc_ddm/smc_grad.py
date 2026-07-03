from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F

from .generation import (
    apply_logits_masks,
    extend_attention_mask,
    get_num_transfer_tokens,
    low_confidence_step,
)
from utils.op_counter import OP_COUNTER

from .smc_base import (
    SMCBaseResult,
    _decode_for_reward,
    _log_weight_summary,
    _score_texts,
    build_lambdas,
    logmeanexp,
)
from .resampling import compute_ess_from_log_w, normalize_weights, resample


@contextmanager
def _temporarily_disable_param_grads(*modules):
    old_states: list[list[bool]] = []
    for module in modules:
        states = []
        for param in module.parameters():
            states.append(bool(param.requires_grad))
            param.requires_grad_(False)
        old_states.append(states)
    try:
        yield
    finally:
        for module, states in zip(modules, old_states):
            for param, old in zip(module.parameters(), states):
                param.requires_grad_(old)


def _forward_logits_from_embeds(
    model,
    x: torch.Tensor,
    inputs_embeds: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None,
    prompt_index: torch.Tensor,
    cfg_scale: float,
    mask_id: int,
) -> torch.Tensor:
    if cfg_scale > 0.0:
        un_x = x.clone()
        un_x[prompt_index] = int(mask_id)
        un_embeds = model.get_input_embeddings()(un_x).detach()
        embeds_cat = torch.cat([inputs_embeds, un_embeds], dim=0)
        attention_cat = (
            torch.cat([attention_mask, attention_mask], dim=0)
            if attention_mask is not None
            else None
        )
        logits = model(inputs_embeds=embeds_cat, attention_mask=attention_cat).logits
        logits, un_logits = torch.chunk(logits, 2, dim=0)
        return un_logits + (cfg_scale + 1.0) * (logits - un_logits)

    return model(inputs_embeds=inputs_embeds, attention_mask=attention_mask).logits


def _finite_logits_for_gumbel(logits: torch.Tensor) -> torch.Tensor:
    if torch.is_floating_point(logits):
        finite_min = torch.finfo(logits.dtype).min
    else:
        finite_min = -1e30
    return torch.where(torch.isfinite(logits), logits, torch.full_like(logits, finite_min))


def _scorer_vocab_size(scorer) -> int | None:
    model = getattr(scorer, "model", None)
    config = getattr(model, "config", None)
    vocab_size = getattr(config, "vocab_size", None)
    return None if vocab_size is None else int(vocab_size)


def _mask_logits_above_vocab(
    logits: torch.Tensor,
    vocab_size: int | None,
) -> torch.Tensor:
    if vocab_size is None or int(vocab_size) >= logits.shape[-1]:
        return logits
    logits = logits.clone()
    logits[..., int(vocab_size) :] = -torch.inf
    return logits


def _reward_inputs(
    completed_one_hot: torch.Tensor,
    full_attention_mask: torch.Tensor | None,
    *,
    prompt_len: int,
    reward_scope: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    reward_scope = reward_scope.lower()
    if reward_scope == "full":
        return completed_one_hot, full_attention_mask
    if reward_scope == "continuation":
        attention = (
            full_attention_mask[:, prompt_len:]
            if full_attention_mask is not None
            else None
        )
        return completed_one_hot[:, prompt_len:], attention
    raise ValueError(
        "reward_scope must be one of ['full', 'continuation']; "
        f"got {reward_scope!r}"
    )


def _selected_token_log_prob(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    transfer_index: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    if float(temperature) == 0.0:
        return torch.zeros(tokens.shape[0], device=tokens.device, dtype=torch.float32)
    log_probs = F.log_softmax(logits.float() / float(temperature), dim=-1)
    token_log_probs = torch.gather(
        log_probs,
        dim=-1,
        index=tokens.unsqueeze(-1),
    ).squeeze(-1)
    return torch.where(
        transfer_index,
        token_log_probs,
        torch.zeros_like(token_log_probs),
    ).sum(dim=-1)


def _compute_strict_guidance(
    *,
    model,
    grad_scorer,
    x: torch.Tensor,
    full_attention_mask: torch.Tensor | None,
    prompt_index: torch.Tensor,
    prompt_len: int,
    scale_cur: torch.Tensor,
    num_x0_samples: int,
    reward_temperature: float,
    reward_scope: str,
    cfg_scale: float,
    mask_id: int,
    logits_eos_inf: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if float(reward_temperature) <= 0.0:
        raise ValueError("SMCgrad strict requires reward_temperature > 0.")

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
    scorer_vocab_size = _scorer_vocab_size(grad_scorer)
    logits = _mask_logits_above_vocab(logits, scorer_vocab_size)
    if scorer_vocab_size is not None:
        invalid_existing = (x >= int(scorer_vocab_size)) & (x != int(mask_id))
        if bool(invalid_existing.any().item()):
            bad_id = int(x[invalid_existing][0].item())
            raise ValueError(
                "Current LLaDA tokens contain an id outside the differentiable "
                f"toxicity classifier vocab: token_id={bad_id}, "
                f"classifier_vocab_size={scorer_vocab_size}."
            )

    mask_index = x == int(mask_id)
    x_one_hot = F.one_hot(x, num_classes=logits.shape[-1]).to(dtype=logits.dtype)
    finite_logits = _finite_logits_for_gumbel(logits)
    rewards = torch.empty(
        x.shape[0],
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
        reward_input, reward_attention = _reward_inputs(
            completed,
            full_attention_mask,
            prompt_len=prompt_len,
            reward_scope=reward_scope,
        )
        if (
            scorer_vocab_size is not None
            and reward_input.shape[-1] != int(scorer_vocab_size)
        ):
            reward_input = reward_input[..., : int(scorer_vocab_size)]
        rewards[:, sample_idx] = grad_scorer.score_token_ids(
            reward_input,
            attention_mask=reward_attention,
        ).float()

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
    return (
        logits.detach(),
        reward_estimate.detach(),
        guidance.detach(),
        guidance_norm.detach(),
    )


def generate_smc_grad(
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
    guidance_eta: float = 1.0,
    skip_special_tokens: bool = True,
    record_trace: bool = False,
) -> SMCBaseResult:
    """Run strict LLaDA SMCgrad with a differentiable LLaDA-tokenized scorer."""
    if prompt.shape[0] != 1:
        raise ValueError("generate_smc_grad currently expects one prompt at a time.")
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
    log_prob_proposal = torch.zeros(num_particles, device=device)
    log_prob_base = torch.zeros(num_particles, device=device)

    ess_trace: list[float] = []
    log_weight_trace: list[dict[str, float]] = []
    resampled_steps: list[int] = []
    reward_trace: list[dict[str, float]] = []
    log_ratio_trace: list[dict[str, float]] = []
    guidance_norm_trace: list[dict[str, float]] = []

    grad_module = getattr(scorer, "model", scorer)
    global_step = 0
    with _temporarily_disable_param_grads(model, grad_module):
        for block_idx in range(num_blocks):
            block_start = prompt_len + block_idx * block_length
            block_end = block_start + block_length
            block_mask_index = x[:, block_start:block_end] == int(mask_id)
            num_transfer_tokens = get_num_transfer_tokens(
                block_mask_index,
                steps_per_block,
            )

            for inner_step in range(steps_per_block):
                scale_cur = lambdas[global_step] / float(alpha)
                scale_next = lambdas[global_step + 1] / float(alpha)
                log_twist_prev = log_twist.clone()
                base_logits, rewards, guidance, guidance_norm = _compute_strict_guidance(
                    model=model,
                    grad_scorer=scorer,
                    x=x,
                    full_attention_mask=full_attention_mask,
                    prompt_index=prompt_index,
                    prompt_len=prompt_len,
                    scale_cur=scale_cur,
                    num_x0_samples=int(num_x0_samples),
                    reward_temperature=float(reward_temperature),
                    reward_scope=str(reward_scope),
                    cfg_scale=float(cfg_scale),
                    mask_id=int(mask_id),
                    logits_eos_inf=bool(logits_eos_inf),
                )

                log_twist = rewards * scale_cur
                incremental_log_w = (
                    log_prob_base - log_prob_proposal
                ) + (log_twist - log_twist_prev)
                log_w = log_w + incremental_log_w

                ess = compute_ess_from_log_w(log_w)
                ess_trace.append(float(ess.item()))
                if record_trace:
                    log_ratio = log_prob_base - log_prob_proposal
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
                        base_logits = base_logits[indices]
                        rewards = rewards[indices]
                        log_twist = log_twist[indices]
                        guidance = guidance[indices]
                        resampled_steps.append(int(global_step))

                active_mask = torch.zeros_like(x, dtype=torch.bool)
                active_mask[:, block_start:block_end] = x[:, block_start:block_end] == int(mask_id)
                guided_logits = base_logits.float()
                guided_logits = guided_logits + float(guidance_eta) * guidance.float() * scale_next
                guided_logits = torch.where(
                    active_mask.unsqueeze(-1),
                    guided_logits,
                    base_logits.float(),
                )
                guided_logits = apply_logits_masks(
                    guided_logits,
                    logits_eos_inf=bool(logits_eos_inf),
                    mask_id=int(mask_id),
                )
                guided_logits = _mask_logits_above_vocab(
                    guided_logits,
                    _scorer_vocab_size(scorer),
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
                    guided_logits,
                    x0,
                    transfer_index,
                    temperature=float(temperature),
                )
                log_prob_base = _selected_token_log_prob(
                    base_logits,
                    x0,
                    transfer_index,
                    temperature=float(temperature),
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
        "method": "smc_grad",
        "grad_estimator": "differentiable_onehot",
        "num_particles": int(num_particles),
        "num_x0_samples": int(num_x0_samples),
        "alpha": float(alpha),
        "guidance_eta": float(guidance_eta),
        "proposal_vocab_size": _scorer_vocab_size(scorer),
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
        "log_prob_ratio": "appendix_c3_selected_tokens",
        "final_mask_count": final_mask_count,
        "total_steps": int(steps),
    }
    if guidance_norm_trace:
        last_guidance = guidance_norm_trace[-1]
        diagnostics["guidance_norm_last"] = last_guidance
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
