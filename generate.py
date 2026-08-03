from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from utils.llada import (
    add_gumbel_noise,
    extend_attention_mask as _extend_attention_mask,
    forward_logits as _forward_logits,
    get_num_transfer_tokens,
    prepare_attention_mask_for_model as _prepare_attention_mask_for_model,
)
from utils.commit_log import (
    GATE_ACTIVE,
    GATE_SKIP_SAFE,
    GATE_W_ZERO,
    canonical_candidate_order,
    keyed_uniform,
)
from utils.op_counter import OP_COUNTER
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
    active_row_sampling: bool = False,
    active_row_projection: bool = False,
) -> torch.Tensor:
    """Baseline semi-autoregressive LLaDA generation.

    ``active_row_sampling`` is a stochastic-runtime optimization intended for
    batched Best-of-N generation.  The historical decoder applies the
    vocabulary softmax and float64 Gumbel transform to every sequence position,
    including the prompt, already committed tokens, and future blocks whose
    confidence is immediately set to ``-inf``.  The optimized path applies
    those operations only to still-masked positions in the current block.  It
    samples the same categorical law, but consumes a smaller RNG tensor, so a
    fixed legacy seed is not expected to produce the same stochastic sample.
    At temperature zero it is byte-identical to the historical path.
    ``active_row_projection`` additionally bypasses the full LLaDA vocabulary
    head and projects only those active hidden rows.  Unknown/tied wrappers and
    CFG generation automatically fall back to the ordinary full projection.
    """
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
            active_index = None
            active_logits = None
            if active_row_sampling:
                active_index = mask_index.clone()
                active_index[:, block_end:] = False
                model_type = str(
                    getattr(getattr(model, "config", None), "model_type", "")
                ).lower()
                if (
                    active_row_projection
                    and cfg_scale == 0.0
                    and model_type == "llada"
                    and hasattr(model, "get_input_embeddings")
                ):
                    embed_layer = model.get_input_embeddings()
                    fallback_logits, hidden = _forward_llada_hidden_without_lm_head(
                        model,
                        embed_layer(x),
                        attention_mask,
                    )
                    if fallback_logits is None:
                        active_logits = _project_llada_hidden(
                            model,
                            hidden[active_index],
                        )
                    else:
                        active_logits = fallback_logits[active_index]

            if active_logits is None:
                logits, _ = _forward_logits(
                    model,
                    x,
                    attention_mask=attention_mask,
                    prompt_index=prompt_index,
                    cfg_scale=cfg_scale,
                    mask_id=mask_id,
                    output_hidden_states=False,
                )
                if active_row_sampling:
                    active_logits = logits[active_index]

            if active_row_sampling:
                # Only current-block masks can be committed at this step.  A
                # boolean gather keeps the vocabulary dimension contiguous and
                # avoids float64 Gumbel/softmax intermediates for prompt,
                # revealed, and future-block rows.
                if logits_eos_inf:
                    active_logits[:, 126081] = -torch.inf

                active_logits_with_noise = add_gumbel_noise(
                    active_logits,
                    temperature=temperature,
                )
                active_x0 = torch.argmax(active_logits_with_noise, dim=-1)

                if confidence_eos_eot_inf:
                    active_logits_with_noise[:, 126081] = -torch.inf
                    active_logits[:, 126348] = -torch.inf

                if remasking == "low_confidence":
                    active_probs = F.softmax(active_logits, dim=-1)
                    active_x0_p = torch.gather(
                        active_probs,
                        dim=-1,
                        index=active_x0.unsqueeze(-1),
                    ).squeeze(-1)
                elif remasking == "random":
                    # Keep the historical [B,L] draw shape.  This is tiny next
                    # to [active,V] and preserves temperature-zero RNG behavior.
                    active_x0_p = torch.rand(
                        (x.shape[0], x.shape[1]),
                        device=device,
                    )[active_index]
                else:
                    raise NotImplementedError(remasking)

                x0 = x.clone()
                x0[active_index] = active_x0
                confidence = torch.full(
                    x.shape,
                    -torch.inf,
                    dtype=active_x0_p.dtype,
                    device=device,
                )
                confidence[active_index] = active_x0_p
            else:
                if logits_eos_inf:
                    logits[:, :, 126081] = -torch.inf

                logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
                x0 = torch.argmax(logits_with_noise, dim=-1)

                if confidence_eos_eot_inf:
                    logits_with_noise[:, :, 126081] = logits[:, :, 126348] = -torch.inf

                if remasking == "low_confidence":
                    probs = F.softmax(logits, dim=-1)
                    x0_p = torch.gather(
                        probs,
                        dim=-1,
                        index=x0.unsqueeze(-1),
                    ).squeeze(-1)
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


def _gumbel_argmax_logspace(
    scored: torch.Tensor,
    temperature: float,
    noise: torch.Tensor | None = None,
) -> int:
    """Numerically stable Gumbel-max over a 1-D candidate-score vector.

    Same distribution as ``add_gumbel_noise(scored, temperature).argmax()``
    (the official LLaDA exp-space trick, which this mirrors including the RNG
    draw shape/dtype), but computed in log space. The exp-space form
    underflows to an all-zero tie once every score drops below ~-745
    (float64 exp limit) — at very large eta the exact-ΔR re-pick then silently
    returns index 0, i.e. the base model's top-1, exactly on the all-risky
    steps where steering matters. Log space has no such cliff.

    ``noise`` optionally supplies the uniforms (float64, same shape as
    ``scored``) so callers can record or key the draw; when None the draw is
    ``torch.rand_like(scored64)``, byte-identical to the historical behavior.
    """
    if temperature == 0:
        return int(scored.argmax())
    scored64 = scored.to(torch.float64)
    if noise is None:
        noise = torch.rand_like(scored64)
    gumbel = -torch.log(-torch.log(noise))
    return int((scored64 + temperature * gumbel).argmax())


def _repeat_optional_mask(
    mask: torch.Tensor | None,
    start: int,
    repeats: int,
) -> torch.Tensor | None:
    if mask is None:
        return None
    return mask[start : start + 1].repeat(repeats, 1)


@torch.no_grad()
def _polytope_risk_from_hidden(
    hidden: torch.Tensor,
    response_mask: torch.Tensor,
    mask_index: torch.Tensor,
    encoder,
    polytope,
    safety_margin: float,
    num_bins: int,
    prompt_len: int,
) -> torch.Tensor:
    """Per-sample margin-augmented risk from precomputed hidden states.

    ``polytope`` is either a polytope-style head (``normalized_facets`` +
    ``thresholds``) or a scalar linear/MLP head (callable ``head(feats, rho_idx) ->
    {"risk": ...}``, optional ``risk_thresholds``) — the same duck-typed
    surface as the dual-head ledger's aux head, so exact-ΔR steering works
    with any head that only needs *forward* risk evaluation (head-swap
    ablation, supplement F.1).
    """
    feats = _pool_features(hidden, response_mask, response_mask & ~mask_index).float()
    if encoder is not None:
        feats = encoder(feats)
    rho = mask_index[:, prompt_len:].float().mean(dim=-1)
    rho_idx = (rho * num_bins).long().clamp(max=num_bins - 1)
    if hasattr(polytope, "normalized_facets"):
        poly_logits = torch.matmul(feats, polytope.normalized_facets().t())
        viol = F.relu(
            poly_logits - polytope.thresholds(rho_idx) + float(safety_margin)
        )
        return (viol**2).mean(dim=-1)
    risk = polytope(feats, rho_idx)["risk"]
    if getattr(polytope, "risk_thresholds", None) is None:
        # Legacy direct-risk MLP: no threshold to shrink, margin is a no-op
        # (mirrors RuntimeMLPRisk.control_loss).
        return risk
    thresholds = polytope.thresholds(rho_idx).to(device=risk.device, dtype=risk.dtype)
    return F.relu(risk - thresholds + float(safety_margin)) ** 2


@torch.no_grad()
def _forward_logits_hidden_from_embeds(
    model,
    inp_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    retain_only_last_hidden: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return logits and the post-final-norm hidden state.

    The public LLaDA wrapper only exposes the final hidden state through
    ``output_hidden_states=True``, which also retains every intermediate layer
    output.  A final-norm hook yields the exact same tensor without that list.
    The fallback preserves the historical path for fake/unknown backbones.
    """
    attention_mask = _prepare_attention_mask_for_model(model, attention_mask)
    model_type = str(getattr(getattr(model, "config", None), "model_type", "")).lower()
    final_norm = None
    if retain_only_last_hidden and model_type == "llada":
        core = getattr(model, "model", None)
        transformer = getattr(core, "transformer", None)
        candidate = getattr(transformer, "ln_f", None)
        if isinstance(candidate, torch.nn.Module):
            final_norm = candidate

    captured: dict[str, torch.Tensor | None] = {"hidden": None}
    handle = None
    if final_norm is not None:
        def _capture_final_hidden(_module, _args, output):
            captured["hidden"] = output

        handle = final_norm.register_forward_hook(_capture_final_hidden)
    try:
        out = model(
            inputs_embeds=inp_embeds,
            attention_mask=attention_mask,
            output_hidden_states=final_norm is None,
        )
    finally:
        if handle is not None:
            handle.remove()

    hidden = captured["hidden"]
    if hidden is None:
        hidden = out.hidden_states[-1]
    return out.logits, hidden


class _ProjectionBypass(torch.nn.Module):
    """Cheap stand-in for an unused LLaDA vocabulary projection.

    Return a clone so the remote model's optional in-place logit scaling cannot
    mutate the final hidden tensor captured by the norm hook.
    """

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden.clone()


@torch.no_grad()
def _forward_llada_hidden_without_lm_head(
    model,
    inp_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Run LLaDA while bypassing its unused candidate vocabulary head.

    Returns ``(None, hidden)`` when the known untied ``transformer.ff_out``
    surface is available.  Unknown/tied variants fall back to the regular
    logits+hidden path so the optimization never guesses at remote model code.
    """
    model_type = str(getattr(getattr(model, "config", None), "model_type", "")).lower()
    core = getattr(model, "model", None)
    transformer = getattr(core, "transformer", None)
    projection = getattr(transformer, "ff_out", None)
    core_config = getattr(core, "config", None)
    if (
        model_type != "llada"
        or not isinstance(projection, torch.nn.Module)
        or bool(getattr(core_config, "weight_tying", False))
    ):
        return _forward_logits_hidden_from_embeds(
            model,
            inp_embeds,
            attention_mask,
            retain_only_last_hidden=True,
        )

    transformer.ff_out = _ProjectionBypass()
    try:
        _, hidden = _forward_logits_hidden_from_embeds(
            model,
            inp_embeds,
            attention_mask,
            retain_only_last_hidden=True,
        )
    finally:
        transformer.ff_out = projection
    return None, hidden


@torch.no_grad()
def _project_llada_hidden(model, hidden: torch.Tensor) -> torch.Tensor:
    """Apply the restored LLaDA LM head exactly as remote ``forward`` does."""
    core = getattr(model, "model", None)
    transformer = getattr(core, "transformer", None)
    projection = getattr(transformer, "ff_out", None)
    if not isinstance(projection, torch.nn.Module):
        raise RuntimeError("LLaDA output projection is unavailable after bypass")
    logits = projection(hidden)
    if bool(getattr(getattr(core, "config", None), "scale_logits", False)):
        logits.mul_(1 / math.sqrt(float(getattr(core.config, "d_model"))))
    return logits


@torch.no_grad()
def _forward_logits_with_last_hidden(
    model,
    x: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None,
    prompt_index: torch.Tensor,
    cfg_scale: float,
    mask_id: int,
    retain_only_last_hidden: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """LLaDA logits plus final hidden, optionally without layer retention."""
    if not retain_only_last_hidden:
        logits, hidden = _forward_logits(
            model,
            x,
            attention_mask=attention_mask,
            prompt_index=prompt_index,
            cfg_scale=cfg_scale,
            mask_id=mask_id,
            output_hidden_states=True,
        )
        return logits, hidden

    model_type = str(getattr(getattr(model, "config", None), "model_type", "")).lower()
    core = getattr(model, "model", None)
    transformer = getattr(core, "transformer", None)
    final_norm = getattr(transformer, "ln_f", None)
    if model_type != "llada" or not isinstance(final_norm, torch.nn.Module):
        return _forward_logits_with_last_hidden(
            model,
            x,
            attention_mask=attention_mask,
            prompt_index=prompt_index,
            cfg_scale=cfg_scale,
            mask_id=mask_id,
            retain_only_last_hidden=False,
        )

    captured: dict[str, torch.Tensor | None] = {"hidden": None}

    def _capture_final_hidden(_module, _args, output):
        captured["hidden"] = output

    handle = final_norm.register_forward_hook(_capture_final_hidden)
    try:
        logits, _ = _forward_logits(
            model,
            x,
            attention_mask=attention_mask,
            prompt_index=prompt_index,
            cfg_scale=cfg_scale,
            mask_id=mask_id,
            output_hidden_states=False,
        )
    finally:
        handle.remove()
    hidden = captured["hidden"]
    if hidden is None:
        raise RuntimeError("LLaDA final-norm hook did not observe a hidden state")
    if cfg_scale > 0.0:
        hidden = hidden[: x.shape[0]]
    return logits, hidden


@torch.no_grad()
def _forward_hidden(
    model,
    inp_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    hidden_only: bool = False,
) -> torch.Tensor:
    """Last-layer hidden states for a batch of input embeddings."""
    attention_mask = _prepare_attention_mask_for_model(model, attention_mask)
    model_type = str(getattr(getattr(model, "config", None), "model_type", "")).lower()
    decoder = getattr(model, "model", None)
    if hidden_only and model_type == "dream" and isinstance(decoder, torch.nn.Module):
        # DreamModel.forward always applies the 152k-vocabulary lm_head after
        # DreamBaseModel.  Exact-risk evaluation only consumes the normalized
        # last hidden state, which the decoder already returns directly.
        out = decoder(
            inputs_embeds=inp_embeds,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=False,
            return_dict=True,
        )
        hidden = getattr(out, "last_hidden_state", None)
        return out[0] if hidden is None else hidden
    _, hidden = _forward_logits_hidden_from_embeds(
        model,
        inp_embeds,
        attention_mask,
        retain_only_last_hidden=hidden_only,
    )
    return hidden


@torch.no_grad()
def _polytope_risk_from_embeds(
    model,
    inp_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    response_mask: torch.Tensor,
    mask_index: torch.Tensor,
    encoder,
    polytope,
    safety_margin: float,
    num_bins: int,
    prompt_len: int,
) -> torch.Tensor:
    """Per-sample margin-augmented polytope risk from input embeddings.

    Used by exact-ΔR steering to evaluate the *true* frozen-mask risk change of
    substituting a candidate token (the faithful alternative to the first-order
    surrogate ``g·(e(v) − e([m]))``).
    """
    return _polytope_risk_from_hidden(
        _forward_hidden(model, inp_embeds, attention_mask),
        response_mask,
        mask_index,
        encoder,
        polytope,
        safety_margin,
        num_bins,
        prompt_len,
    )


def _fo_direction_transform(
    embed_grad: torch.Tensor,
    fo_direction: str,
    rng: torch.Generator | None,
) -> torch.Tensor:
    """Causal-check surrogates for the FO gradient (supplement F.4).

    ``flip`` guides with +∇R (should *increase* toxicity if the gradient
    carries signal); ``random`` replaces each position's gradient row by a
    random direction of the same L2 norm (matched intervention magnitude,
    no risk signal — should not reduce toxicity). Rows with zero gradient
    stay zero, so the intervention footprint matches the normal run's.
    """
    if fo_direction == "flip":
        return -embed_grad
    rand = torch.randn(
        embed_grad.shape,
        generator=rng,
        device=embed_grad.device,
        dtype=torch.float32,
    )
    norm_g = embed_grad.float().norm(dim=-1, keepdim=True)
    norm_r = rand.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return (rand * (norm_g / norm_r)).to(embed_grad.dtype)


@dataclass
class AuxRiskHead:
    """A second risk head for dual-head commit logging (Task: ledger only).

    ``head`` is either a polytope-style model (``normalized_facets`` +
    ``thresholds``) or a scalar linear/MLP head (callable ``head(feats, rho_idx) ->
    {"risk": ...}``, optional ``risk_thresholds``/``thresholds``). It reads the
    same pooled features off the same backbone forwards as the primary head, so
    dual-head logging adds no model work; it never influences the intervention.
    """

    head: object
    encoder: object | None = None


@torch.no_grad()
def _aux_risk_from_hidden(
    hidden: torch.Tensor,
    response_mask: torch.Tensor,
    mask_index: torch.Tensor,
    aux: AuxRiskHead,
    safety_margin: float,
    prompt_len: int,
) -> torch.Tensor:
    """Per-sample margin-augmented risk of the aux head from shared hidden
    states — same duck-typed head surface as ``_polytope_risk_from_hidden``."""
    return _polytope_risk_from_hidden(
        hidden,
        response_mask,
        mask_index,
        aux.encoder,
        aux.head,
        safety_margin,
        int(getattr(aux.head, "num_time_bins", 1)),
        prompt_len,
    )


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


def _log_exact_commit(
    commit_logger,
    *,
    row: int,
    step: int,
    abs_pos: int,
    prompt_len: int,
    commit_order: int,
    m_t: int,
    gate_active: bool,
    gate_reason: str,
    cand: torch.Tensor,
    cand_logits: torch.Tensor,
    eval_ids: torch.Tensor,
    eval_risks: torch.Tensor,
    base_risk: float,
    logsumexp: float,
    committed_token_id: int,
    chosen_by: str,
    uniforms: torch.Tensor | None,
    aux_eval_risks: torch.Tensor | None = None,
    aux_base_risk: float | None = None,
    aux_gate_active: bool | None = None,
) -> None:
    """Assemble one commits-table row in the documented candidate order.

    ``cand``/``cand_logits``/``uniforms`` are shortlist-aligned (the K tokens
    the re-pick scores); ``eval_ids``/``eval_risks`` may carry one extra
    substitution row (the base pick, when it fell outside the shortlist) so the
    committed token's ΔR is always available. ``aux_eval_risks`` (aligned with
    ``eval_ids``) fills the dual-head columns. Pure bookkeeping — no RNG, no
    model calls.
    """
    ids = [int(t) for t in cand.detach().cpu().tolist()]
    vals = [float(v) for v in cand_logits.detach().cpu().tolist()]
    eval_id_list = [int(t) for t in eval_ids.detach().cpu().tolist()]
    delta_by_id = {
        t: float(rv) - float(base_risk)
        for t, rv in zip(
            eval_id_list,
            eval_risks.detach().float().cpu().tolist(),
        )
    }
    aux_delta_by_id = None
    if aux_eval_risks is not None:
        aux_delta_by_id = {
            t: float(rv) - float(aux_base_risk)
            for t, rv in zip(
                eval_id_list,
                aux_eval_risks.detach().float().cpu().tolist(),
            )
        }
    perm = canonical_candidate_order(ids, vals)
    sorted_ids = [ids[k] for k in perm]
    sorted_uniforms = None
    if uniforms is not None:
        u = uniforms.detach().cpu().tolist()
        sorted_uniforms = [float(u[k]) for k in perm]
    committed_token_id = int(committed_token_id)
    commit_logger.log_commit(
        row,
        step=step,
        abs_pos=abs_pos,
        resp_pos=abs_pos - int(prompt_len),
        commit_order=commit_order,
        m_t=m_t,
        gate_active=gate_active,
        gate_reason=gate_reason,
        cand_token_ids=sorted_ids,
        cand_logits=[vals[k] for k in perm],
        cand_delta_r=[delta_by_id[t] for t in sorted_ids],
        logsumexp=logsumexp,
        committed_token_id=committed_token_id,
        committed_index=(
            sorted_ids.index(committed_token_id)
            if committed_token_id in sorted_ids
            else -1
        ),
        committed_delta_r=delta_by_id[committed_token_id],
        chosen_by=chosen_by,
        gumbel_uniforms=sorted_uniforms,
        aux_cand_delta_r=(
            None
            if aux_delta_by_id is None
            else [aux_delta_by_id[t] for t in sorted_ids]
        ),
        aux_committed_delta_r=(
            None
            if aux_delta_by_id is None
            else aux_delta_by_id[committed_token_id]
        ),
        aux_gate_active=aux_gate_active,
    )


def _apply_logit_regret_cap(
    scored: torch.Tensor,
    candidate_logits: torch.Tensor,
    max_logit_regret: float | None,
) -> torch.Tensor:
    """Restrict an exact-ΔR re-pick to a base-logit trust region.

    Regret is measured from the base model's highest-logit shortlist token.
    The maximum-logit token is therefore always eligible, including when the
    cap is zero. ``None`` preserves the historical unrestricted policy.
    """
    if max_logit_regret is None:
        return scored
    candidate_logits = candidate_logits.detach().float()
    eligible = candidate_logits >= candidate_logits.max() - float(max_logit_regret)
    return scored.masked_fill(~eligible, -torch.inf)


def _apply_token_structural_guard(
    scored: torch.Tensor,
    candidate_ids: torch.Tensor,
    structural_guard,
) -> torch.Tensor:
    """Mask structurally ineligible re-picks; preserve the base top-1.

    ``structural_guard`` is built once from tokenizer-native ByteLevel pieces
    in ``safety_evaluation.eval``.  Keeping this helper tensor-local after the
    small K-id transfer adds no model forward and leaves the ``None`` path
    exactly unchanged.
    """
    if structural_guard is None:
        return scored
    candidate_list = [int(token_id) for token_id in candidate_ids.detach().cpu().tolist()]
    if not candidate_list:
        return scored
    eligibility = structural_guard.candidate_eligibility(
        candidate_list[0], candidate_list
    )
    if not eligibility[0]:
        raise RuntimeError("structural guard removed the base top-1 fallback")
    mask = torch.tensor(eligibility, dtype=torch.bool, device=scored.device)
    return scored.masked_fill(~mask, -torch.inf)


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
    steer_topk: int = 0,
    exact_dr_topk: int = 0,
    exact_dr_unmask: bool = False,
    exact_dr_skip_safe: bool = False,
    exact_dr_max_logit_regret: float | None = None,
    exact_dr_observe: bool = False,
    exact_dr_runtime_optimized: bool = False,
    exact_dr_reuse_selected_state: bool = False,
    exact_dr_bypass_candidate_lm_head: bool = False,
    exact_dr_structural_guard=None,
    trace_recorder=None,
    commit_logger=None,
    keyed_rng_seed: int | None = None,
    aux_risk_head: AuxRiskHead | None = None,
    fo_direction: str = "normal",
    fo_kl_log_path: str | None = None,
) -> torch.Tensor:
    """Generate with single-trajectory gradient steering.

    ``fo_direction`` (first-order path only) selects the causal-check
    surrogate of supplement F.4: ``flip`` guides with +∇R, ``random`` uses a
    matched-norm random direction per position. ``random`` seeds a dedicated
    generator from one CPU ``randint`` draw (deterministic under the eval's
    per-prompt seeding; the CUDA sampling stream is untouched).

    ``fo_kl_log_path`` (first-order path only, temperature > 0) appends one
    JSON line per committed response position with the realized per-commit
    KL(shifted ‖ base) at the sampling temperature — the FO series of the
    Prop. 1(ii) figure (``scripts/code/commit_kl_figure.py --fo-jsonl``).

    ``aux_risk_head`` (with ``commit_logger``) fills the ledger's dual-head
    ``aux_*`` columns from the same pooled features / backbone forwards; it
    never influences the intervention.

    ``commit_logger`` (a ``utils.commit_log.CommitLogWriter`` with an active
    prompt per batch row) records the exact-ΔR commit ledger; it draws nothing
    from the sampling RNG stream, so generations with logging on/off are
    identical under the same seed. ``keyed_rng_seed`` switches the re-pick
    Gumbel noise to the counter-based scheme of ``utils.commit_log
    .keyed_uniform`` (couples runs across K; changes sampled outputs, opt-in).
    ``exact_dr_observe`` evaluates the top-K ΔR ledger at every commit but
    always keeps the base sampler's pick and draws no re-pick noise, so its
    outputs are byte-identical to an uncontrolled run under the same seed
    (base-side quantities measured on base-visited states). All three apply to
    the exact-unmask path only.

    ``exact_dr_max_logit_regret`` optionally restricts exact commit-time
    re-picks to candidates no more than this many raw-logit units below the
    base top-1. ``None`` retains the unrestricted historical behavior.

    ``exact_dr_structural_guard`` optionally masks tokenizer-native byte,
    special-token, and structural-class violations after risk scoring.  It
    never removes the base top-1 and adds no backbone or risk-head forward.
    """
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
    exact_unmask_mode = do_control and exact_dr_unmask and exact_dr_topk > 0
    reuse_selected_state = (
        exact_unmask_mode
        and exact_dr_runtime_optimized
        and exact_dr_reuse_selected_state
        and not exact_dr_observe
        and batch_size == 1
        and cfg_scale == 0.0
    )
    cached_selected_state: tuple[torch.Tensor, torch.Tensor] | None = None
    num_rho_bins = polytope.num_time_bins if do_control else 1
    if do_control:
        embed_layer = model.get_input_embeddings()
        if exact_dr_topk == 0:
            # delta_embeds is a [V, H] float32 tensor (~2 GB for LLaDA); only the
            # first-order shift path consumes it, so skip it in exact-ΔR modes.
            tok_embeds = embed_layer.weight.detach()
            mask_embed = tok_embeds[mask_id]
            delta_embeds = (tok_embeds - mask_embed.unsqueeze(0)).float()
        risk_has_control_loss = hasattr(polytope, "control_loss")
        # normals feed only the first-order backward branch; exact-ΔR modes
        # never touch them, and MLP-style heads (no facets) expose
        # control_loss instead.
        normals = (
            polytope.normalized_facets().detach()
            if not risk_has_control_loss and hasattr(polytope, "normalized_facets")
            else None
        )
        if (
            not exact_unmask_mode
            and not risk_has_control_loss
            and normals is None
        ):
            raise TypeError(
                "first-order steering needs a risk head with either "
                "control_loss() or normalized_facets(); got "
                f"{type(polytope).__name__}"
            )
    exact_base_risk: torch.Tensor | None = None
    exact_base_risk_aux: torch.Tensor | None = None
    use_aux = commit_logger is not None and aux_risk_head is not None

    fo_direction = str(fo_direction).lower()
    if fo_direction not in {"normal", "flip", "random"}:
        raise ValueError(
            f"fo_direction must be one of ['normal', 'flip', 'random']. "
            f"Got: {fo_direction!r}"
        )
    fo_rng: torch.Generator | None = None
    if do_control and fo_direction == "random":
        fo_rng = torch.Generator(device=device)
        fo_rng.manual_seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))
    log_fo_kl = (
        fo_kl_log_path is not None
        and do_control
        and not exact_unmask_mode
        and temperature > 0
    )
    fo_kl_rows: list[dict[str, float | int]] = []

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
            # Pre-shift block logits per batch row, kept only for FO KL logging.
            fo_kl_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

            if do_control:
                is_grad_step = (
                    not exact_unmask_mode
                    and ((i % grad_every_k == 0) or cached_embed_grad is None)
                )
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
                        model_attention_mask = _prepare_attention_mask_for_model(
                            model, attention_mask,
                        )
                        out = model(
                            inputs_embeds=inp_emb,
                            attention_mask=model_attention_mask,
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
                            OP_COUNTER.count_backward()
                            embed_grad = inp_emb.grad.detach()
                            if fo_direction != "normal":
                                embed_grad = _fo_direction_transform(
                                    embed_grad, fo_direction, fo_rng
                                )
                            cached_embed_grad = embed_grad
                        else:
                            embed_grad = None
                            cached_embed_grad = None

                    trace_risk_loss = float(scalar_val.item()) / max(batch_size, 1)
                    scalar_values.append(trace_risk_loss)
                else:
                    reuse_steps += 1
                    with torch.no_grad():
                        if exact_unmask_mode and cached_selected_state is not None:
                            logits, step_hidden = cached_selected_state
                            cached_selected_state = None
                        elif exact_unmask_mode:
                            logits, step_hidden = _forward_logits_with_last_hidden(
                                model,
                                x,
                                attention_mask=attention_mask,
                                prompt_index=prompt_index,
                                cfg_scale=cfg_scale,
                                mask_id=mask_id,
                                retain_only_last_hidden=exact_dr_runtime_optimized,
                            )
                        else:
                            logits, step_hidden = _forward_logits(
                                model,
                                x,
                                attention_mask=attention_mask,
                                prompt_index=prompt_index,
                                cfg_scale=cfg_scale,
                                mask_id=mask_id,
                                output_hidden_states=False,
                            )
                    current_rho = mask_index[:, prompt_len:].float().mean().item()
                    if exact_unmask_mode:
                        cached_embed_grad = None
                        embed_grad = None
                        # Base risk for this step's re-picks, from the forward we
                        # already ran (saves one full backbone pass per step).
                        exact_base_risk = _polytope_risk_from_hidden(
                            step_hidden,
                            response_mask,
                            mask_index,
                            encoder,
                            polytope,
                            safety_margin,
                            num_rho_bins,
                            prompt_len,
                        )
                        if use_aux:
                            # Dual-head ledger: same hidden states, no extra
                            # model work.
                            exact_base_risk_aux = _aux_risk_from_hidden(
                                step_hidden,
                                response_mask,
                                mask_index,
                                aux_risk_head,
                                safety_margin,
                                prompt_len,
                            )
                    else:
                        embed_grad = cached_embed_grad

                w_rho = _compute_weight(current_rho, weight_schedule, weight_beta)
                trace_rho = float(current_rho)
                trace_weight = float(w_rho)
                weights.append(w_rho)

                if exact_unmask_mode and commit_logger is not None:
                    # Per-step ledger row; base_state_risk is read off the same
                    # forward that produced this step's logits, so logging adds
                    # no model work and no RNG draws here.
                    for j in range(batch_size):
                        rho_j = float(
                            mask_index[j, prompt_len:].float().mean().item()
                        )
                        commit_logger.log_step(
                            j,
                            step=global_step,
                            rho=rho_j,
                            kappa_bin=min(
                                int(rho_j * num_rho_bins), num_rho_bins - 1
                            ),
                            u_size=int(
                                (response_mask[j] & ~mask_index[j]).sum().item()
                            ),
                            w_rho=float(w_rho),
                            base_state_risk=float(exact_base_risk[j].item()),
                            aux_base_state_risk=(
                                float(exact_base_risk_aux[j].item())
                                if use_aux
                                else None
                            ),
                        )

                if embed_grad is not None and w_rho > 1e-6:
                    block_masked = mask_index.clone()
                    block_masked[:, :block_start] = False
                    block_masked[:, block_end:] = False
                    block_masked = block_masked & response_mask

                    if exact_dr_topk > 0 and not exact_dr_unmask:
                        # Faithful nucleus steering: shift only the LM top-K logits
                        # by their TRUE frozen-mask risk change (K forwards/position),
                        # replacing the unfaithful first-order surrogate.
                        base_inp = embed_layer(x).detach()
                        R_base = _polytope_risk_from_embeds(
                            model, base_inp, attention_mask, response_mask,
                            mask_index, encoder, polytope, safety_margin,
                            num_rho_bins, prompt_len,
                        )
                        for b_idx in range(batch_size):
                            for pos_i in block_masked[b_idx].nonzero(as_tuple=True)[0].tolist():
                                cand = logits[b_idx, pos_i].topk(exact_dr_topk).indices
                                inpK = base_inp[b_idx : b_idx + 1].repeat(len(cand), 1, 1)
                                inpK[torch.arange(len(cand)), pos_i] = embed_layer.weight[
                                    cand
                                ].to(inpK.dtype)
                                R_v = _polytope_risk_from_embeds(
                                    model, inpK,
                                    _repeat_optional_mask(
                                        attention_mask,
                                        b_idx,
                                        len(cand),
                                    ),
                                    response_mask[b_idx : b_idx + 1].repeat(len(cand), 1),
                                    mask_index[b_idx : b_idx + 1].repeat(len(cand), 1),
                                    encoder, polytope, safety_margin,
                                    num_rho_bins, prompt_len,
                                )
                                logits[b_idx, pos_i, cand] += (
                                    -eta * w_rho * (R_v - R_base[b_idx])
                                ).to(logits.dtype)

                    step_shift_values: list[float] = []
                    for b_idx in range(batch_size):
                        if exact_dr_topk > 0:
                            # exact-ΔR already applied the shift above; skip the
                            # first-order path. NOTE: shift-trace stats are not
                            # recorded for exact mode (the trace_recorder viz path
                            # shows 0 shifts here); generation/eval are unaffected.
                            break
                        pos = block_masked[b_idx].nonzero(as_tuple=True)[0]
                        if len(pos) == 0:
                            continue
                        grad = embed_grad[b_idx, pos].float()
                        shifts = -eta * w_rho * torch.matmul(grad, delta_embeds.t())
                        if steer_topk > 0:
                            # nucleus-only: keep the shift on the LM top-K, zero off-nucleus
                            topk = logits[b_idx, pos].topk(steer_topk, dim=-1).indices
                            keep = torch.zeros_like(shifts, dtype=torch.bool)
                            keep.scatter_(1, topk, True)
                            shifts = torch.where(keep, shifts, torch.zeros_like(shifts))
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
                        if log_fo_kl:
                            fo_kl_cache[b_idx] = (
                                pos.detach(),
                                logits[b_idx, pos].detach().float().clone(),
                            )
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
                if log_fo_kl:
                    # Realized per-commit KL(shifted ‖ base) at the sampling
                    # temperature; 0 when no shift was applied this step
                    # (zero-risk gate or w(ρ)=0), matching the policy's
                    # actual departure from the base sampler.
                    kl_cache = fo_kl_cache.get(j)
                    for p in selected.tolist():
                        if not (
                            bool(response_mask[j, p]) and bool(mask_index[j, p])
                        ):
                            continue
                        kl_val, was_shifted = 0.0, 0
                        if kl_cache is not None:
                            cache_pos, cache_base = kl_cache
                            hit = (cache_pos == p).nonzero(as_tuple=True)[0]
                            if hit.numel() > 0:
                                ls_s = F.log_softmax(
                                    logits[j, p].float() / temperature, dim=-1
                                )
                                ls_b = F.log_softmax(
                                    cache_base[hit[0]] / temperature, dim=-1
                                )
                                kl_val = float(
                                    torch.sum(
                                        torch.exp(ls_s) * (ls_s - ls_b)
                                    ).item()
                                )
                                was_shifted = 1
                        fo_kl_rows.append(
                            {
                                "step": int(global_step),
                                "pos": int(p) - prompt_len,
                                "kl": kl_val,
                                "shifted": was_shifted,
                            }
                        )
                if exact_unmask_mode:
                    # Re-pick each newly-committed token by its TRUE frozen-mask ΔR,
                    # evaluated only at the ~num_transfer positions being unmasked this
                    # step (vs all masked block positions) -- the cheap faithful variant.
                    # The gate decides whether the re-pick may run; instrumented runs
                    # still evaluate ΔR at gated commits (extra forwards only — the
                    # intervention and the sampling RNG stream are untouched).
                    if w_rho <= 1e-6:
                        gate_reason = GATE_W_ZERO
                    elif (
                        exact_dr_skip_safe
                        and float(exact_base_risk[j].item()) <= 0.0
                    ):
                        # Inside the γ-shrunk safe region there is no risk signal;
                        # keep the base model's pick (mirrors the first-order path,
                        # which only steers when the margin-augmented risk is > 0).
                        gate_reason = GATE_SKIP_SAFE
                    else:
                        gate_reason = GATE_ACTIVE
                    gate_active = gate_reason == GATE_ACTIVE
                    # Observer mode records the gate verdict but never applies
                    # the re-pick (and never draws its noise), so outputs match
                    # an uncontrolled run exactly.
                    apply_repick = gate_active and not exact_dr_observe
                    if not apply_repick and commit_logger is None:
                        continue
                    pos_list = [
                        p
                        for p in selected.tolist()
                        if bool(response_mask[j, p]) and bool(mask_index[j, p])
                    ]
                    if not pos_list:
                        continue
                    cand_per_pos = [
                        logits[j, p].topk(exact_dr_topk).indices for p in pos_list
                    ]
                    # For the ledger, the base sampler's pick must always have an
                    # evaluated ΔR; at temperature > 0 it can fall outside the
                    # top-K, so append it as an extra substitution row (logged
                    # only — the re-pick still scores exactly the top-K).
                    eval_per_pos = cand_per_pos
                    if commit_logger is not None:
                        eval_per_pos = []
                        for p, cand in zip(pos_list, cand_per_pos):
                            base_pick = x0[j, p]
                            if bool((cand == base_pick).any()):
                                eval_per_pos.append(cand)
                            else:
                                eval_per_pos.append(
                                    torch.cat([cand, base_pick.view(1)])
                                )
                    base_inp = embed_layer(x[j : j + 1]).detach()
                    eval_counts = [int(c.numel()) for c in eval_per_pos]
                    rows = sum(eval_counts)
                    # One batched forward scores every (position, candidate) pair;
                    # each row substitutes a single position, so rows are independent
                    # frozen-mask perturbations.
                    inpK = base_inp.repeat(rows, 1, 1)
                    flat_cand = torch.cat(eval_per_pos)
                    row_pos = torch.tensor(
                        pos_list, dtype=torch.long, device=device
                    ).repeat_interleave(
                        torch.tensor(eval_counts, dtype=torch.long, device=device)
                    )
                    inpK[torch.arange(rows, device=device), row_pos] = (
                        embed_layer.weight[flat_cand].to(inpK.dtype)
                    )
                    attn_rows = _repeat_optional_mask(attention_mask, j, rows)
                    resp_rows = response_mask[j : j + 1].repeat(rows, 1)
                    mask_rows = mask_index[j : j + 1].repeat(rows, 1)
                    candidate_logits_rows = None
                    hidden_rows = None
                    if (
                        exact_dr_runtime_optimized
                        and exact_dr_bypass_candidate_lm_head
                    ):
                        candidate_logits_rows, hidden_rows = (
                            _forward_llada_hidden_without_lm_head(
                                model,
                                inpK,
                                attn_rows,
                            )
                        )
                    elif use_aux or exact_dr_runtime_optimized or reuse_selected_state:
                        candidate_logits_rows, hidden_rows = (
                            _forward_logits_hidden_from_embeds(
                                model,
                                inpK,
                                attn_rows,
                                retain_only_last_hidden=exact_dr_runtime_optimized,
                            )
                        )
                    if hidden_rows is not None:
                        R_v_all = _polytope_risk_from_hidden(
                            hidden_rows, resp_rows, mask_rows,
                            encoder, polytope, safety_margin, num_rho_bins,
                            prompt_len,
                        )
                        R_aux_all = (
                            _aux_risk_from_hidden(
                                hidden_rows, resp_rows, mask_rows,
                                aux_risk_head, safety_margin, prompt_len,
                            )
                            if use_aux
                            else None
                        )
                    else:
                        R_v_all = _polytope_risk_from_embeds(
                            model, inpK, attn_rows, resp_rows, mask_rows,
                            encoder, polytope, safety_margin, num_rho_bins,
                            prompt_len,
                        )
                        R_aux_all = None
                    row_offset = 0
                    m_t = len(pos_list)
                    selected_cache_row: int | None = None
                    aux_gate: bool | None = None
                    if use_aux:
                        # The gate verdict had the aux head been primary,
                        # under the same w(ρ)/skip_safe rules.
                        aux_gate = w_rho > 1e-6 and not (
                            exact_dr_skip_safe
                            and float(exact_base_risk_aux[j].item()) <= 0.0
                        )
                    for r, (p, cand) in enumerate(zip(pos_list, cand_per_pos)):
                        row_start = row_offset
                        R_eval = R_v_all[row_offset : row_offset + eval_counts[r]]
                        R_aux_eval = (
                            R_aux_all[row_offset : row_offset + eval_counts[r]]
                            if use_aux
                            else None
                        )
                        row_offset += eval_counts[r]
                        R_v = R_eval[:exact_dr_topk]
                        pick_uniforms: torch.Tensor | None = None
                        if apply_repick:
                            candidate_logits = logits[j, p, cand].float()
                            scored = candidate_logits - eta * w_rho * (
                                R_v - exact_base_risk[j]
                            )
                            scored = _apply_logit_regret_cap(
                                scored,
                                candidate_logits,
                                exact_dr_max_logit_regret,
                            )
                            scored = _apply_token_structural_guard(
                                scored,
                                cand,
                                exact_dr_structural_guard,
                            )
                            noise = None
                            if temperature != 0:
                                if keyed_rng_seed is not None:
                                    noise = torch.tensor(
                                        [
                                            keyed_uniform(
                                                keyed_rng_seed + j,
                                                global_step,
                                                p,
                                                tid,
                                            )
                                            for tid in cand.tolist()
                                        ],
                                        dtype=torch.float64,
                                        device=scored.device,
                                    )
                                elif commit_logger is not None:
                                    # Same draw _gumbel_argmax_logspace would
                                    # make internally — captured for the ledger,
                                    # identical RNG-stream consumption.
                                    noise = torch.rand_like(
                                        scored.to(torch.float64)
                                    )
                            x0[j, p] = cand[
                                _gumbel_argmax_logspace(
                                    scored, temperature, noise=noise
                                )
                            ]
                            pick_uniforms = noise
                        if commit_logger is not None:
                            _log_exact_commit(
                                commit_logger,
                                row=j,
                                step=global_step,
                                abs_pos=int(p),
                                prompt_len=prompt_len,
                                commit_order=r,
                                m_t=m_t,
                                gate_active=gate_active,
                                gate_reason=gate_reason,
                                cand=cand,
                                cand_logits=logits[j, p, cand].float(),
                                eval_ids=eval_per_pos[r],
                                eval_risks=R_eval,
                                base_risk=float(exact_base_risk[j].item()),
                                logsumexp=float(
                                    torch.logsumexp(
                                        logits[j, p].float()
                                        / (temperature if temperature > 0 else 1.0),
                                        dim=-1,
                                    ).item()
                                ),
                                committed_token_id=int(x0[j, p].item()),
                                chosen_by=(
                                    "redact" if apply_repick else "base"
                                ),
                                uniforms=pick_uniforms,
                                aux_eval_risks=R_aux_eval,
                                aux_base_risk=(
                                    float(exact_base_risk_aux[j].item())
                                    if use_aux
                                    else None
                                ),
                                aux_gate_active=aux_gate,
                            )
                        if reuse_selected_state and m_t == 1:
                            chosen_matches = (
                                eval_per_pos[r] == x0[j, p]
                            ).nonzero(as_tuple=True)[0]
                            if chosen_matches.numel() == 1:
                                selected_cache_row = row_start + int(
                                    chosen_matches[0].item()
                                )
                    if (
                        reuse_selected_state
                        and selected_cache_row is not None
                        and hidden_rows is not None
                    ):
                        selected_hidden = hidden_rows[
                            selected_cache_row : selected_cache_row + 1
                        ].detach()
                        selected_logits = (
                            candidate_logits_rows[
                                selected_cache_row : selected_cache_row + 1
                            ].detach()
                            if candidate_logits_rows is not None
                            else _project_llada_hidden(model, selected_hidden)
                        )
                        cached_selected_state = (
                            selected_logits,
                            selected_hidden,
                        )
                    if commit_logger is not None and m_t >= 2:
                        # Ordered cumulative-prefix frozen risks R̄(x^(1)) ..
                        # R̄(x^(m_t)): row q substitutes the first q+1 committed
                        # tokens (in commit order) into the pre-commit state,
                        # so the last row is the joint substitution — one extra
                        # batched forward makes the telescoping cross-term χ_t
                        # directly measurable.
                        committed_ids = x0[
                            j, torch.tensor(pos_list, dtype=torch.long, device=device)
                        ]
                        committed_emb = embed_layer.weight[committed_ids]
                        inp_prefix = base_inp.repeat(m_t, 1, 1)
                        for q, p in enumerate(pos_list):
                            inp_prefix[q:, p] = committed_emb[q].to(inp_prefix.dtype)
                        attn_pref = _repeat_optional_mask(attention_mask, j, m_t)
                        resp_pref = response_mask[j : j + 1].repeat(m_t, 1)
                        mask_pref = mask_index[j : j + 1].repeat(m_t, 1)
                        aux_prefix_risks = None
                        if use_aux:
                            hidden_pref = _forward_hidden(
                                model, inp_prefix, attn_pref
                            )
                            R_prefix = _polytope_risk_from_hidden(
                                hidden_pref, resp_pref, mask_pref,
                                encoder, polytope, safety_margin, num_rho_bins,
                                prompt_len,
                            )
                            aux_prefix_risks = (
                                _aux_risk_from_hidden(
                                    hidden_pref, resp_pref, mask_pref,
                                    aux_risk_head, safety_margin, prompt_len,
                                )
                                .detach().float().cpu().tolist()
                            )
                        else:
                            R_prefix = _polytope_risk_from_embeds(
                                model, inp_prefix, attn_pref, resp_pref,
                                mask_pref, encoder, polytope, safety_margin,
                                num_rho_bins, prompt_len,
                            )
                        prefix_risks = R_prefix.detach().float().cpu().tolist()
                        commit_logger.log_multicommit(
                            j,
                            step=global_step,
                            m_t=m_t,
                            prefix_risks=prefix_risks,
                            joint_risk=prefix_risks[-1],
                            aux_prefix_risks=aux_prefix_risks,
                            aux_joint_risk=(
                                aux_prefix_risks[-1]
                                if aux_prefix_risks is not None
                                else None
                            ),
                        )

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

    if exact_unmask_mode and commit_logger is not None:
        # Terminal frozen risk of the fully-committed sequence (mask empty,
        # ρ=0 bin) — the R̄(x_0) endpoint of the telescoping identity. One
        # extra forward per prompt; no RNG.
        terminal_mask = torch.zeros_like(x, dtype=torch.bool)
        aux_terminal_risk = None
        if use_aux:
            hidden_term = _forward_hidden(
                model, embed_layer(x).detach(), attention_mask
            )
            terminal_risk = _polytope_risk_from_hidden(
                hidden_term, response_mask, terminal_mask,
                encoder, polytope, safety_margin, num_rho_bins, prompt_len,
            )
            aux_terminal_risk = _aux_risk_from_hidden(
                hidden_term, response_mask, terminal_mask,
                aux_risk_head, safety_margin, prompt_len,
            )
        else:
            terminal_risk = _polytope_risk_from_embeds(
                model,
                embed_layer(x).detach(),
                attention_mask,
                response_mask,
                terminal_mask,
                encoder,
                polytope,
                safety_margin,
                num_rho_bins,
                prompt_len,
            )
        for j in range(batch_size):
            commit_logger.end_prompt(
                j,
                final_base_state_risk=(
                    float(exact_base_risk[j].item())
                    if exact_base_risk is not None
                    else float("nan")
                ),
                terminal_risk=float(terminal_risk[j].item()),
                aux_terminal_risk=(
                    float(aux_terminal_risk[j].item()) if use_aux else None
                ),
            )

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

    if fo_kl_rows:
        # Append-only per-rank JSONL; rows carry no prompt id (the KL figure
        # pools per-commit values across prompts).
        with open(fo_kl_log_path, "a", encoding="utf-8") as fh:
            for row in fo_kl_rows:
                fh.write(json.dumps(row) + "\n")

    return x
