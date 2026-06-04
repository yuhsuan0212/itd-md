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


def _trace_token_entries(
    token_ids: torch.Tensor,
    values: torch.Tensor,
    value_name: str,
) -> list[dict[str, float | int]]:
    return [
        {"token_id": int(token_id), value_name: float(value)}
        for token_id, value in zip(
            token_ids.detach().cpu().tolist(),
            values.detach().float().cpu().tolist(),
        )
    ]


def _build_shift_trace_details(
    *,
    batch_index: int,
    positions: torch.Tensor,
    prompt_len: int,
    base_logits: torch.Tensor,
    shifts: torch.Tensor,
    local_indices: torch.Tensor,
    top_k: int,
    detail_kind: str,
) -> list[dict[str, object]]:
    if local_indices.numel() == 0:
        return []

    shifts = shifts.detach().float()
    base_logits = base_logits.detach().float()
    shifted_logits = base_logits + shifts
    mean_abs = shifts.abs().mean(dim=-1)
    max_abs = shifts.abs().amax(dim=-1)
    k = min(max(1, int(top_k)), shifts.shape[-1])

    detailed_positions: list[dict[str, object]] = []
    for local_idx in local_indices.detach().cpu().tolist():
        shift_vec = shifts[local_idx]
        base_vec = base_logits[local_idx]
        shifted_vec = shifted_logits[local_idx]

        positive_shift, positive_ids = torch.topk(shift_vec, k=k)
        negative_magnitude, negative_ids = torch.topk(-shift_vec, k=k)
        negative_shift = -negative_magnitude
        base_top, base_ids = torch.topk(base_vec, k=k)
        shifted_top, shifted_ids = torch.topk(shifted_vec, k=k)

        abs_pos = int(positions[local_idx].item())
        detailed_positions.append(
            {
                "detail_kind": detail_kind,
                "batch_index": int(batch_index),
                "absolute_position": abs_pos,
                "response_position": abs_pos - int(prompt_len),
                "mean_abs_shift": float(mean_abs[local_idx].item()),
                "max_abs_shift": float(max_abs[local_idx].item()),
                "top_positive_shift": _trace_token_entries(
                    positive_ids,
                    positive_shift,
                    "shift",
                ),
                "top_negative_shift": _trace_token_entries(
                    negative_ids,
                    negative_shift,
                    "shift",
                ),
                "top_base_logits": _trace_token_entries(
                    base_ids,
                    base_top,
                    "logit",
                ),
                "top_shifted_logits": _trace_token_entries(
                    shifted_ids,
                    shifted_top,
                    "logit",
                ),
            }
        )
    return detailed_positions


def _build_shift_trace_positions(
    *,
    batch_index: int,
    positions: torch.Tensor,
    prompt_len: int,
    base_logits: torch.Tensor,
    shifts: torch.Tensor,
    top_k: int,
    max_positions: int,
) -> tuple[list[dict[str, object]], list[dict[str, float | int]]]:
    if positions.numel() == 0:
        return [], []

    shifts = shifts.detach().float()
    base_logits = base_logits.detach().float()
    shifted_logits = base_logits + shifts
    mean_abs = shifts.abs().mean(dim=-1)
    max_abs = shifts.abs().amax(dim=-1)

    position_summaries = [
        {
            "batch_index": int(batch_index),
            "absolute_position": int(abs_pos),
            "response_position": int(abs_pos) - int(prompt_len),
            "mean_abs_shift": float(mean_val),
            "max_abs_shift": float(max_val),
        }
        for abs_pos, mean_val, max_val in zip(
            positions.detach().cpu().tolist(),
            mean_abs.detach().cpu().tolist(),
            max_abs.detach().cpu().tolist(),
        )
    ]

    k = min(max(1, int(top_k)), shifts.shape[-1])
    focus_count = min(max(1, int(max_positions)), positions.numel())
    _, focus_indices = torch.topk(max_abs, k=focus_count)
    detailed_positions = _build_shift_trace_details(
        batch_index=batch_index,
        positions=positions,
        prompt_len=prompt_len,
        base_logits=base_logits,
        shifts=shifts,
        local_indices=focus_indices,
        top_k=k,
        detail_kind="largest_shift",
    )

    return detailed_positions, position_summaries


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
    trace_recorder=None,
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
            global_step = num_block * steps_per_block + i
            trace_rho = None
            trace_weight = 0.0
            trace_risk_loss = None
            trace_is_grad_step = False
            trace_position_details: list[dict[str, object]] = []
            trace_position_summaries: list[dict[str, float | int]] = []
            trace_shift_abs_sum = 0.0
            trace_shift_value_count = 0
            trace_shift_max_abs = 0.0
            trace_num_shifted_positions = 0
            trace_shift_cache: dict[
                int,
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            ] = {}

            if do_control:
                is_grad_step = (i % grad_every_k == 0) or cached_embed_grad is None
                trace_is_grad_step = bool(is_grad_step)
                if is_grad_step:
                    grad_steps += 1
                    with torch.enable_grad():
                        inp_emb = (
                            embed_layer(x)
                            .detach()
                            .contiguous()
                            .requires_grad_(True)
                        )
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

                    trace_risk_loss = float(scalar_val.item()) / max(batch_size, 1)
                    scalar_values.append(trace_risk_loss)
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
                trace_rho = float(current_rho)
                trace_weight = float(w_rho)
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
                        if trace_recorder is not None:
                            base_logits = logits[b_idx, pos].detach().float()
                            trace_shift_cache[b_idx] = (
                                pos.detach(),
                                base_logits,
                                shifts.detach().float(),
                            )
                            (
                                detailed_positions,
                                position_summaries,
                            ) = _build_shift_trace_positions(
                                batch_index=b_idx,
                                positions=pos,
                                prompt_len=prompt_len,
                                base_logits=base_logits,
                                shifts=shifts,
                                top_k=getattr(trace_recorder, "top_k", 12),
                                max_positions=getattr(
                                    trace_recorder,
                                    "max_positions_per_step",
                                    4,
                                ),
                            )
                            trace_position_details.extend(detailed_positions)
                            trace_position_summaries.extend(position_summaries)
                            shift_abs = shifts.detach().float().abs()
                            trace_shift_abs_sum += float(shift_abs.sum().item())
                            trace_shift_value_count += int(shift_abs.numel())
                            trace_shift_max_abs = max(
                                trace_shift_max_abs,
                                float(shift_abs.max().item()),
                            )
                            trace_num_shifted_positions += int(pos.numel())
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

            if trace_recorder is not None and do_control:
                transferred_positions: list[dict[str, float | int]] = []
                for b_idx in range(batch_size):
                    selected_positions = transfer_index[b_idx].nonzero(as_tuple=True)[0]
                    selected_positions = selected_positions[
                        selected_positions >= prompt_len
                    ]
                    for pos in selected_positions.detach().cpu().tolist():
                        token_id = int(x0[b_idx, pos].item())
                        transferred_positions.append(
                            {
                                "batch_index": int(b_idx),
                                "absolute_position": int(pos),
                                "response_position": int(pos) - int(prompt_len),
                                "token_id": token_id,
                                "confidence": float(x0_p[b_idx, pos].item()),
                            }
                        )
                    cache = trace_shift_cache.get(b_idx, None)
                    if cache is not None and selected_positions.numel() > 0:
                        cached_positions, cached_base_logits, cached_shifts = cache
                        local_indices: list[int] = []
                        for selected_pos in selected_positions:
                            matches = (
                                cached_positions == selected_pos
                            ).nonzero(as_tuple=True)[0]
                            if matches.numel() > 0:
                                local_indices.append(int(matches[0].item()))
                        if local_indices:
                            existing_keys = {
                                (
                                    int(item["batch_index"]),
                                    int(item["absolute_position"]),
                                )
                                for item in trace_position_details
                            }
                            transferred_details = _build_shift_trace_details(
                                batch_index=b_idx,
                                positions=cached_positions,
                                prompt_len=prompt_len,
                                base_logits=cached_base_logits,
                                shifts=cached_shifts,
                                local_indices=torch.tensor(
                                    local_indices,
                                    dtype=torch.long,
                                    device=cached_positions.device,
                                ),
                                top_k=getattr(trace_recorder, "top_k", 12),
                                detail_kind="transferred",
                            )
                            for detail in transferred_details:
                                key = (
                                    int(detail["batch_index"]),
                                    int(detail["absolute_position"]),
                                )
                                if key not in existing_keys:
                                    trace_position_details.append(detail)
                                    existing_keys.add(key)
                                else:
                                    for item in trace_position_details:
                                        if (
                                            int(item["batch_index"]),
                                            int(item["absolute_position"]),
                                        ) == key:
                                            item["detail_kind"] = (
                                                "largest_shift_and_transferred"
                                            )
                                            break

                for item in trace_position_details:
                    b_idx = int(item["batch_index"])
                    pos = int(item["absolute_position"])
                    item["sampled_token_id"] = int(x0[b_idx, pos].item())
                    item["sampled_confidence"] = float(x0_p[b_idx, pos].item())
                    item["transferred"] = bool(transfer_index[b_idx, pos].item())

                trace_recorder.record_step(
                    step=global_step,
                    block_index=num_block,
                    inner_step=i,
                    rho=trace_rho,
                    weight=trace_weight,
                    risk_loss=trace_risk_loss,
                    is_grad_step=trace_is_grad_step,
                    mean_abs_shift=(
                        trace_shift_abs_sum / trace_shift_value_count
                        if trace_shift_value_count
                        else 0.0
                    ),
                    max_abs_shift=trace_shift_max_abs,
                    num_shifted_positions=trace_num_shifted_positions,
                    position_shift_summary=trace_position_summaries,
                    focused_positions=trace_position_details,
                    transferred_positions=transferred_positions,
                )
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
