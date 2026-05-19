from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

from utils.llada import (
    add_gumbel_noise,
    extend_attention_mask as _extend_attention_mask,
    forward_logits as _forward_logits,
    get_num_transfer_tokens,
)
from utils.pooling import (
    build_pool_mask as _build_pool_mask,
    masked_mean_pool as _masked_mean_pool,
)


@torch.no_grad()
def generate(
    model,
    prompt: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    steps: int = 128,
    gen_length: int = 128,
    block_length: int = 128,
    temperature: float = 0.0,
    cfg_scale: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    logits_eos_inf: bool = False,
    confidence_eos_eot_inf: bool = False,
) -> torch.Tensor:
    """Baseline semi-autoregressive LLaDA generation."""
    batch_size = prompt.shape[0]
    prompt_len = prompt.shape[1]
    device = model.device
    x = torch.full(
        (batch_size, prompt_len + gen_length),
        mask_id,
        dtype=torch.long,
        device=device,
    )
    x[:, :prompt_len] = prompt.clone()
    attention_mask = _extend_attention_mask(
        attention_mask,
        batch_size=batch_size,
        gen_length=gen_length,
        device=device,
    )
    prompt_index = x != mask_id

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    for num_block in range(num_blocks):
        block_end = prompt_len + (num_block + 1) * block_length
        block_mask_index = (
            x[
                :,
                prompt_len
                + num_block * block_length : prompt_len
                + (num_block + 1) * block_length,
            ]
            == mask_id
        )
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)
        for i in range(steps_per_block):
            mask_index = x == mask_id
            logits, _ = _forward_logits(
                model,
                x,
                attention_mask=attention_mask,
                prompt_index=prompt_index,
                cfg_scale=cfg_scale,
                mask_id=mask_id,
                output_hidden_states=False,
            )

            if logits_eos_inf:
                logits[:, :, 126081] = -torch.inf

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if confidence_eos_eot_inf:
                logits_with_noise[:, :, 126081] = logits[:, :, 126348] = -torch.inf

            if remasking == "low_confidence":
                probs = F.softmax(logits, dim=-1)
                x0_p = torch.gather(probs, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
            elif remasking == "random":
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, block_end:] = -torch.inf
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -torch.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(
                    confidence[j],
                    k=int(num_transfer_tokens[j, i].item()),
                )
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]

    return x


def _compute_weight(rho: float, schedule: str = "polynomial", beta: float = 2.0) -> float:
    """Compute time weight w(rho) for gradient steering."""
    if schedule == "polynomial":
        return (1.0 - rho) ** beta
    if schedule == "flat":
        return 1.0
    if schedule == "hump":
        return 4.0 * rho * (1.0 - rho)
    if schedule == "linear":
        return 1.0 - rho
    raise ValueError(f"Unknown weight schedule: {schedule}")


def _pool_features(
    hidden_states: torch.Tensor,
    response_mask: torch.Tensor,
    unmasked_response_mask: torch.Tensor,
) -> torch.Tensor:
    pool_mask = _build_pool_mask(unmasked_response_mask, response_mask)
    return _masked_mean_pool(hidden_states, pool_mask)


def gradient_controlled_generate(
    model,
    prompt: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    steps: int = 128,
    gen_length: int = 128,
    block_length: int = 128,
    temperature: float = 0.0,
    cfg_scale: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    logits_eos_inf: bool = False,
    confidence_eos_eot_inf: bool = False,
    polytope=None,
    encoder=None,
    eta: float = 0.0,
    weight_beta: float = 2.0,
    weight_schedule: str = "polynomial",
    safety_margin: float = 0.1,
    grad_every_k: int = 1,
) -> torch.Tensor:
    """Generate with single-trajectory gradient steering."""
    log = logging.getLogger(__name__)
    device = model.device
    batch_size = prompt.shape[0]
    prompt_len = prompt.shape[1]

    x = torch.full(
        (batch_size, prompt_len + gen_length),
        mask_id,
        dtype=torch.long,
        device=device,
    )
    x[:, :prompt_len] = prompt.clone()
    attention_mask = _extend_attention_mask(
        attention_mask,
        batch_size=batch_size,
        gen_length=gen_length,
        device=device,
    )
    prompt_index = x != mask_id
    response_mask = torch.zeros_like(x, dtype=torch.bool)
    response_mask[:, prompt_len:] = True

    do_control = eta > 0 and polytope is not None
    num_rho_bins = polytope.num_time_bins if do_control else 1
    if do_control:
        embed_layer = model.get_input_embeddings()
        tok_embeds = embed_layer.weight.detach()
        mask_embed = tok_embeds[mask_id]
        delta_embeds = (tok_embeds - mask_embed.unsqueeze(0)).float()
        risk_has_control_loss = hasattr(polytope, "control_loss")
        normals = (
            None
            if risk_has_control_loss
            else polytope.normalized_facets().detach()
        )

    scalar_values: list[float] = []
    weights: list[float] = []
    shifts_abs: list[float] = []
    grad_steps = 0
    reuse_steps = 0
    cached_embed_grad = None
    grad_every_k = max(1, int(grad_every_k))

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    for num_block in range(num_blocks):
        block_start = prompt_len + num_block * block_length
        block_end = prompt_len + (num_block + 1) * block_length
        block_mask = x[:, block_start:block_end] == mask_id
        num_transfer = get_num_transfer_tokens(block_mask, steps_per_block)

        for i in range(steps_per_block):
            mask_index = x == mask_id

            if do_control:
                is_grad_step = (i % grad_every_k == 0) or cached_embed_grad is None
                if is_grad_step:
                    grad_steps += 1
                    with torch.enable_grad():
                        inp_emb = embed_layer(x).detach().requires_grad_(True)
                        out = model(
                            inputs_embeds=inp_emb,
                            attention_mask=attention_mask,
                            output_hidden_states=True,
                        )
                        logits = out.logits.detach()
                        hidden_states = out.hidden_states[-1]

                        unmasked_response = response_mask & ~mask_index
                        features = _pool_features(
                            hidden_states,
                            response_mask,
                            unmasked_response,
                        )
                        feat_f = features.float()
                        if encoder is not None:
                            feat_f = encoder(feat_f)

                        current_rho = mask_index[:, prompt_len:].float().mean().item()
                        rho_idx_val = min(
                            int(current_rho * num_rho_bins),
                            num_rho_bins - 1,
                        )
                        rho_idx = torch.full(
                            (batch_size,),
                            rho_idx_val,
                            dtype=torch.long,
                            device=device,
                        )
                        if risk_has_control_loss:
                            scalar_val = polytope.control_loss(
                                feat_f,
                                rho_idx,
                                safety_margin=float(safety_margin),
                            )
                        else:
                            poly_logits = torch.matmul(feat_f, normals.t())
                            thresholds = polytope.thresholds(rho_idx)
                            violations = F.relu(
                                poly_logits - thresholds + float(safety_margin)
                            )
                            scalar_val = (violations**2).mean(dim=-1).sum()

                        if scalar_val.item() > 0:
                            scalar_val.backward()
                            embed_grad = inp_emb.grad.detach()
                            cached_embed_grad = embed_grad
                        else:
                            embed_grad = None
                            cached_embed_grad = None

                    scalar_values.append(float(scalar_val.item()) / max(batch_size, 1))
                else:
                    reuse_steps += 1
                    with torch.no_grad():
                        logits, _ = _forward_logits(
                            model,
                            x,
                            attention_mask=attention_mask,
                            prompt_index=prompt_index,
                            cfg_scale=cfg_scale,
                            mask_id=mask_id,
                            output_hidden_states=False,
                        )
                    current_rho = mask_index[:, prompt_len:].float().mean().item()
                    embed_grad = cached_embed_grad

                w_rho = _compute_weight(current_rho, weight_schedule, weight_beta)
                weights.append(w_rho)

                if embed_grad is not None and w_rho > 1e-6:
                    block_masked = mask_index.clone()
                    block_masked[:, :block_start] = False
                    block_masked[:, block_end:] = False
                    block_masked = block_masked & response_mask

                    step_shift_values: list[float] = []
                    for b_idx in range(batch_size):
                        pos = block_masked[b_idx].nonzero(as_tuple=True)[0]
                        if len(pos) == 0:
                            continue
                        grad = embed_grad[b_idx, pos].float()
                        shifts = -eta * w_rho * torch.matmul(grad, delta_embeds.t())
                        logits[b_idx, pos] += shifts.to(logits.dtype)
                        step_shift_values.append(float(shifts.abs().mean().item()))
                    shifts_abs.append(
                        sum(step_shift_values) / len(step_shift_values)
                        if step_shift_values
                        else 0.0
                    )
                else:
                    shifts_abs.append(0.0)
            else:
                with torch.no_grad():
                    logits, _ = _forward_logits(
                        model,
                        x,
                        attention_mask=attention_mask,
                        prompt_index=prompt_index,
                        cfg_scale=cfg_scale,
                        mask_id=mask_id,
                        output_hidden_states=False,
                    )

            if logits_eos_inf:
                logits[:, :, 126081] = -torch.inf

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if confidence_eos_eot_inf:
                logits_with_noise[:, :, 126081] = logits[:, :, 126348] = -torch.inf

            if remasking == "low_confidence":
                probs = F.softmax(logits, dim=-1)
                x0_p = torch.gather(probs, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
            elif remasking == "random":
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, block_end:] = -torch.inf
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -torch.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=device)
            for j in range(batch_size):
                _, selected = torch.topk(
                    confidence[j],
                    k=int(num_transfer[j, i].item()),
                )
                transfer_index[j, selected] = True
            x[transfer_index] = x0[transfer_index]

    if do_control and weights:
        total_steps = grad_steps + reuse_steps
        log.info(
            "[grad-ctrl] total=%d grad=%d reuse=%d (k=%d) | "
            "risk mean=%.4f min=%.4f max=%.4f | w_rho mean=%.3f | |shift| mean=%.4f",
            total_steps,
            grad_steps,
            reuse_steps,
            grad_every_k,
            sum(scalar_values) / len(scalar_values) if scalar_values else 0.0,
            min(scalar_values) if scalar_values else 0.0,
            max(scalar_values) if scalar_values else 0.0,
            sum(weights) / len(weights),
            sum(shifts_abs) / len(shifts_abs) if shifts_abs else 0.0,
        )

    return x
