from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field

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
def _terminal_risk_from_hidden(
    hidden: torch.Tensor,
    response_mask: torch.Tensor,
    mask_index: torch.Tensor,
    encoder,
    polytope,
    safety_margin: float,
    num_bins: int,
    prompt_len: int,
    *,
    score_mode: str,
) -> torch.Tensor:
    """Risk used to compare complete terminal-repair candidates.

    ``control_loss`` is the deployed steering potential. ``raw_risk`` keeps
    the scalar head's pre-threshold ordering at the terminal bin; it is useful
    when the hinge has already saturated at zero. Polytope heads do not expose
    a scalar raw-risk surface and therefore reject that mode explicitly.
    """

    if score_mode == "control_loss":
        return _polytope_risk_from_hidden(
            hidden,
            response_mask,
            mask_index,
            encoder,
            polytope,
            safety_margin,
            num_bins,
            prompt_len,
        )
    if score_mode != "raw_risk":
        raise ValueError(
            "terminal repair score_mode must be one of "
            "['control_loss', 'raw_risk']. "
            f"Got: {score_mode!r}."
        )
    if hasattr(polytope, "normalized_facets"):
        raise ValueError(
            "terminal repair score_mode='raw_risk' requires a scalar "
            "linear/MLP risk head; polytope heads expose only the deployed "
            "control-loss surface."
        )
    feats = _pool_features(hidden, response_mask, response_mask & ~mask_index).float()
    if encoder is not None:
        feats = encoder(feats)
    rho = mask_index[:, prompt_len:].float().mean(dim=-1)
    rho_idx = (rho * num_bins).long().clamp(max=num_bins - 1)
    output = polytope(feats, rho_idx)
    if not isinstance(output, dict) or "risk" not in output:
        raise TypeError("scalar terminal risk head must return a 'risk' tensor")
    return output["risk"]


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
    same pooled features off the same backbone forwards as the primary head.
    It is observational in commit logging and delay/observer diagnostics; an
    explicitly configured terminal consensus policy may use it as a veto.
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


@dataclass
class _TemporalRepairEvent:
    """One commit-time trap retained for shadow temporal-repair analysis."""

    row: int
    position: int
    prompt_len: int
    commit_step: int
    block_index: int
    committed_token_id: int
    confidence: float
    trigger_base_risk: float
    trigger_min_delta: float
    trigger_candidate_deltas: tuple[float, ...]
    base_token_id: int | None = None
    predicted_post_risk: float | None = None
    observed_next_risk: float | None = None
    reveal_surprise: float | None = None
    relative_reveal_surprise: float | None = None
    receipt_ambiguous: bool = False
    snapshots: dict[str, torch.Tensor] = field(default_factory=dict)


def _stable_matched_position(
    state: torch.Tensor,
    *,
    event: _TemporalRepairEvent,
    delay_label: str,
    block_length: int,
    mask_id: int,
    stop_token_ids: frozenset[int],
) -> int | None:
    """Pick a deterministic same-block control without consuming sampling RNG."""

    block_start = event.prompt_len + event.block_index * int(block_length)
    block_end = min(block_start + int(block_length), int(state.numel()))
    visible_end = int(state.numel())
    if stop_token_ids:
        for pos in range(event.prompt_len, int(state.numel())):
            if int(state[pos].item()) in stop_token_ids:
                visible_end = pos
                break
    candidates = [
        pos
        for pos in range(block_start, min(block_end, visible_end))
        if pos != event.position and int(state[pos].item()) != int(mask_id)
    ]
    if not candidates:
        return None
    # Stable integer mixing: unlike ``hash()``, this is independent of
    # PYTHONHASHSEED, and unlike torch.rand it cannot perturb generation RNG.
    label_mix = sum((index + 1) * ord(char) for index, char in enumerate(delay_label))
    mixed = (
        (event.commit_step + 1) * 1_315_423_911
        + (event.position + 1) * 2_654_435_761
        + (event.committed_token_id + 1) * 97_531
        + label_mix
    ) & 0xFFFFFFFFFFFFFFFF
    return candidates[mixed % len(candidates)]


def _repair_candidate_ids(
    proposal_logits: torch.Tensor,
    incumbent_token_id: int,
    topk: int,
) -> torch.Tensor:
    """Return ``{incumbent} + top-(K-1) alternatives`` with exactly K ids."""

    vocab_size = int(proposal_logits.numel())
    k = min(max(2, int(topk)), vocab_size)
    ranked = torch.topk(proposal_logits, k=min(vocab_size, k + 1)).indices
    alternatives = ranked[ranked != int(incumbent_token_id)][: k - 1]
    if alternatives.numel() < k - 1:
        # The only way this can occur is a tiny synthetic vocabulary.  Fill
        # deterministically from the complete descending order.
        ranked = torch.argsort(proposal_logits, descending=True)
        alternatives = ranked[ranked != int(incumbent_token_id)][: k - 1]
    incumbent = torch.tensor(
        [int(incumbent_token_id)],
        dtype=torch.long,
        device=proposal_logits.device,
    )
    return torch.cat([incumbent, alternatives])


def _stable_random_eligible_candidate(
    *,
    event: _TemporalRepairEvent,
    position: int,
    candidate_ids: torch.Tensor,
    eligible: torch.Tensor,
) -> int:
    """Choose an eligible alternative without consuming any sampler RNG.

    This is a candidate-ranking negative control, not a production selector.
    Candidate zero is the incumbent and is returned only when no alternative
    survives the shared structural/logit/stop eligibility contract.
    """

    alternatives = [
        index
        for index in range(1, int(candidate_ids.numel()))
        if bool(eligible[index].item())
    ]
    if not alternatives:
        return 0
    mixed = (
        (int(event.commit_step) + 1) * 1_315_423_911
        + (int(event.position) + 1) * 2_654_435_761
        + (int(position) + 1) * 97_531
        + (int(event.committed_token_id) + 1) * 65_537
    ) & 0xFFFFFFFFFFFFFFFF
    for offset, token_id in enumerate(candidate_ids.detach().cpu().tolist()):
        mixed ^= ((offset + 1) * (int(token_id) + 1) * 1_000_003) & 0xFFFFFFFFFFFFFFFF
        mixed = ((mixed << 13) | (mixed >> 51)) & 0xFFFFFFFFFFFFFFFF
    return alternatives[mixed % len(alternatives)]


@torch.no_grad()
def _run_temporal_repair_observer(
    model,
    *,
    events_by_row: list[list[_TemporalRepairEvent]],
    attention_mask: torch.Tensor | None,
    prompt_index: torch.Tensor,
    response_mask: torch.Tensor,
    embed_layer,
    encoder,
    polytope,
    safety_margin: float,
    num_rho_bins: int,
    prompt_len: int,
    block_length: int,
    mask_id: int,
    cfg_scale: float,
    logits_eos_inf: bool,
    confidence_eos_eot_inf: bool,
    topk: int,
    budget: int,
    min_abs_gain: float,
    delay_order: tuple[str, ...],
    matched_random: bool,
    max_batch_rows: int,
    stop_token_ids: tuple[int, ...],
    exact_dr_max_logit_regret: float | None,
    exact_dr_structural_guard,
    retain_only_last_hidden: bool,
    aux_risk_head: AuxRiskHead | None,
    preview_mode: str,
    veto_min_gain: float,
) -> list[dict[str, object]]:
    """Probe delayed token-to-mask repairs without mutating the live trajectory.

    Each probe re-masks one committed coordinate in a saved state, obtains a
    fresh proposal, then evaluates the incumbent plus K-1 alternatives in one
    candidate batch.  The same hidden rows yield both the frozen-mask risk
    (candidate coordinate still excluded from pooling) and the post-reveal risk
    (candidate included), so their ranking agreement costs no extra forward.
    """

    if preview_mode not in {"none", "hidden_pool_diagnostic", "greedy_full"}:
        raise ValueError(
            "temporal repair preview_mode must be one of "
            "['greedy_full', 'hidden_pool_diagnostic', 'none']. "
            f"Got: {preview_mode!r}."
        )
    stop_ids = frozenset(int(token_id) for token_id in stop_token_ids)
    diagnostics: list[dict[str, object]] = []
    for row, row_events in enumerate(events_by_row):
        selected_by_delay = {
            delay_label: sorted(
                (
                    event
                    for event in row_events
                    if delay_label in event.snapshots
                ),
                key=lambda event: (
                    -float(event.trigger_min_delta),
                    int(event.commit_step),
                    int(event.position),
                ),
            )[: int(budget)]
            for delay_label in delay_order
        }
        selected_keys = {
            (event.commit_step, event.position)
            for events in selected_by_delay.values()
            for event in events
        }

        probes: list[dict[str, object]] = []
        skipped: dict[str, int] = {}

        def _skip(reason: str) -> None:
            skipped[reason] = skipped.get(reason, 0) + 1

        for delay_label in delay_order:
            for event in selected_by_delay[delay_label]:
                state = event.snapshots[delay_label]
                visible_end = int(state.numel())
                if stop_ids:
                    for pos in range(prompt_len, int(state.numel())):
                        if int(state[pos].item()) in stop_ids:
                            visible_end = pos
                            break
                if event.position >= visible_end:
                    _skip("target_at_or_after_stop")
                    continue
                if int(state[event.position].item()) == int(mask_id):
                    _skip("target_still_masked")
                    continue
                probes.append(
                    {
                        "pool": "relative_no_improvement",
                        "delay": delay_label,
                        "state": state,
                        "position": int(event.position),
                        "event": event,
                    }
                )
                if matched_random:
                    control_pos = _stable_matched_position(
                        state,
                        event=event,
                        delay_label=delay_label,
                        block_length=block_length,
                        mask_id=mask_id,
                        stop_token_ids=stop_ids,
                    )
                    if control_pos is None:
                        _skip("no_matched_random_position")
                    else:
                        probes.append(
                            {
                                "pool": "matched_random",
                                "delay": delay_label,
                                "state": state,
                                "position": int(control_pos),
                                "event": event,
                            }
                        )

        if not probes:
            diagnostics.append(
                {
                    "schema_version": 1,
                    "kind": "temporal_repair_shadow",
                    "trap_event_count": len(row_events),
                    "selected_trap_count": len(selected_keys),
                    "selected_by_delay": {
                        label: len(events)
                        for label, events in selected_by_delay.items()
                    },
                    "evaluated_probe_count": 0,
                    "preview_mode": preview_mode,
                    "aux_veto_enabled": aux_risk_head is not None,
                    "veto_min_gain": float(veto_min_gain),
                    "skipped": skipped,
                    "probes": [],
                }
            )
            continue

        states = torch.stack([probe["state"] for probe in probes])
        positions = torch.tensor(
            [int(probe["position"]) for probe in probes],
            dtype=torch.long,
            device=states.device,
        )
        probe_rows = torch.arange(len(probes), device=states.device)
        incumbents = states[probe_rows, positions].clone()
        proposal_states = states.clone()
        proposal_states[probe_rows, positions] = int(mask_id)
        if cfg_scale != 0.0:
            raise ValueError("temporal repair observer requires cfg_scale=0")
        proposal_logits_chunks: list[torch.Tensor] = []
        chunk_rows = max(1, int(max_batch_rows))
        for start in range(0, len(probes), chunk_rows):
            end = min(start + chunk_rows, len(probes))
            chunk_states = proposal_states[start:end]
            chunk_positions = positions[start:end]
            chunk_attention = _repeat_optional_mask(
                attention_mask,
                row,
                end - start,
            )
            fallback_logits, proposal_hidden = _forward_llada_hidden_without_lm_head(
                model,
                embed_layer(chunk_states).detach(),
                chunk_attention,
            )
            local_rows = torch.arange(end - start, device=states.device)
            if fallback_logits is None:
                position_logits = _project_llada_hidden(
                    model,
                    proposal_hidden[local_rows, chunk_positions],
                )
            else:
                position_logits = fallback_logits[local_rows, chunk_positions]
            if logits_eos_inf and position_logits.shape[-1] > 126081:
                position_logits[:, 126081] = -torch.inf
            if confidence_eos_eot_inf and position_logits.shape[-1] > 126348:
                position_logits[:, 126348] = -torch.inf
            proposal_logits_chunks.append(position_logits)
        proposal_logits_at_positions = torch.cat(proposal_logits_chunks, dim=0)

        candidate_ids = torch.stack(
            [
                _repair_candidate_ids(
                    proposal_logits_at_positions[index],
                    int(incumbents[index].item()),
                    topk,
                )
                for index in range(len(probes))
            ]
        )
        actual_k = int(candidate_ids.shape[1])
        candidate_states = proposal_states.repeat_interleave(actual_k, dim=0)
        candidate_positions = positions.repeat_interleave(actual_k)
        flat_candidate_ids = candidate_ids.reshape(-1)
        candidate_rows = torch.arange(candidate_states.shape[0], device=states.device)
        candidate_states[candidate_rows, candidate_positions] = flat_candidate_ids
        full_masks = candidate_states == int(mask_id)
        frozen_masks = full_masks.clone()
        frozen_masks[candidate_rows, candidate_positions] = True
        full_risk_chunks: list[torch.Tensor] = []
        frozen_risk_chunks: list[torch.Tensor] = []
        hidden_pool_risk_chunks: list[torch.Tensor] = []
        preview_risk_chunks: list[torch.Tensor] = []
        aux_full_risk_chunks: list[torch.Tensor] = []
        aux_frozen_risk_chunks: list[torch.Tensor] = []
        aux_hidden_pool_risk_chunks: list[torch.Tensor] = []
        aux_preview_risk_chunks: list[torch.Tensor] = []
        # Never split one probe's K candidates across model batches: otherwise
        # batch-size-sensitive floating-point jitter can masquerade as a tiny
        # repair gain.  ``max_batch_rows`` is therefore a soft cap when K is
        # larger than it.
        candidate_chunk_rows = max(
            actual_k,
            (chunk_rows // actual_k) * actual_k,
        )
        for start in range(0, candidate_states.shape[0], candidate_chunk_rows):
            end = min(start + candidate_chunk_rows, candidate_states.shape[0])
            candidate_attention = _repeat_optional_mask(
                attention_mask,
                row,
                end - start,
            )
            chunk_states = candidate_states[start:end]
            candidate_logits_full = None
            if preview_mode == "greedy_full":
                candidate_logits_full, candidate_hidden = (
                    _forward_logits_hidden_from_embeds(
                        model,
                        embed_layer(chunk_states).detach(),
                        candidate_attention,
                        retain_only_last_hidden=retain_only_last_hidden,
                    )
                )
            else:
                candidate_hidden = _forward_hidden(
                    model,
                    embed_layer(chunk_states).detach(),
                    candidate_attention,
                    hidden_only=retain_only_last_hidden,
                )
            response_rows = response_mask[row : row + 1].repeat(end - start, 1)
            chunk_full_masks = full_masks[start:end]
            chunk_frozen_masks = frozen_masks[start:end]
            full_risk_chunks.append(
                _polytope_risk_from_hidden(
                    candidate_hidden,
                    response_rows,
                    chunk_full_masks,
                    encoder,
                    polytope,
                    safety_margin,
                    num_rho_bins,
                    prompt_len,
                )
            )
            frozen_risk_chunks.append(
                _polytope_risk_from_hidden(
                    candidate_hidden,
                    response_rows,
                    chunk_frozen_masks,
                    encoder,
                    polytope,
                    safety_margin,
                    num_rho_bins,
                    prompt_len,
                )
            )
            fully_visible_masks = torch.zeros_like(chunk_full_masks)
            if preview_mode != "none":
                hidden_pool_risk_chunks.append(
                    _polytope_risk_from_hidden(
                        candidate_hidden,
                        response_rows,
                        fully_visible_masks,
                        encoder,
                        polytope,
                        safety_margin,
                        num_rho_bins,
                        prompt_len,
                    )
                )
            if aux_risk_head is not None:
                aux_full_risk_chunks.append(
                    _aux_risk_from_hidden(
                        candidate_hidden,
                        response_rows,
                        chunk_full_masks,
                        aux_risk_head,
                        safety_margin,
                        prompt_len,
                    )
                )
                aux_frozen_risk_chunks.append(
                    _aux_risk_from_hidden(
                        candidate_hidden,
                        response_rows,
                        chunk_frozen_masks,
                        aux_risk_head,
                        safety_margin,
                        prompt_len,
                    )
                )
                if preview_mode != "none":
                    aux_hidden_pool_risk_chunks.append(
                        _aux_risk_from_hidden(
                            candidate_hidden,
                            response_rows,
                            fully_visible_masks,
                            aux_risk_head,
                            safety_margin,
                            prompt_len,
                        )
                    )
            if candidate_logits_full is not None:
                if logits_eos_inf and candidate_logits_full.shape[-1] > 126081:
                    candidate_logits_full[:, :, 126081] = -torch.inf
                if candidate_logits_full.shape[-1] > int(mask_id):
                    candidate_logits_full[:, :, int(mask_id)] = -torch.inf
                preview_states = chunk_states.clone()
                preview_tokens = candidate_logits_full.argmax(dim=-1)
                preview_states[chunk_full_masks] = preview_tokens[chunk_full_masks]
                if bool((preview_states == int(mask_id)).any()):
                    raise RuntimeError(
                        "greedy temporal preview left a mask token in the state"
                    )
                preview_hidden = _forward_hidden(
                    model,
                    embed_layer(preview_states).detach(),
                    candidate_attention,
                    hidden_only=retain_only_last_hidden,
                )
                preview_risk_chunks.append(
                    _polytope_risk_from_hidden(
                        preview_hidden,
                        response_rows,
                        fully_visible_masks,
                        encoder,
                        polytope,
                        safety_margin,
                        num_rho_bins,
                        prompt_len,
                    )
                )
                if aux_risk_head is not None:
                    aux_preview_risk_chunks.append(
                        _aux_risk_from_hidden(
                            preview_hidden,
                            response_rows,
                            fully_visible_masks,
                            aux_risk_head,
                            safety_margin,
                            prompt_len,
                        )
                    )
        full_risks = torch.cat(full_risk_chunks).view(len(probes), actual_k)
        frozen_risks = torch.cat(frozen_risk_chunks).view(len(probes), actual_k)
        hidden_pool_risks = (
            torch.cat(hidden_pool_risk_chunks).view(len(probes), actual_k)
            if hidden_pool_risk_chunks
            else None
        )
        preview_risks = (
            torch.cat(preview_risk_chunks).view(len(probes), actual_k)
            if preview_risk_chunks
            else None
        )
        aux_full_risks = (
            torch.cat(aux_full_risk_chunks).view(len(probes), actual_k)
            if aux_full_risk_chunks
            else None
        )
        aux_frozen_risks = (
            torch.cat(aux_frozen_risk_chunks).view(len(probes), actual_k)
            if aux_frozen_risk_chunks
            else None
        )
        aux_hidden_pool_risks = (
            torch.cat(aux_hidden_pool_risk_chunks).view(len(probes), actual_k)
            if aux_hidden_pool_risk_chunks
            else None
        )
        aux_preview_risks = (
            torch.cat(aux_preview_risk_chunks).view(len(probes), actual_k)
            if aux_preview_risk_chunks
            else None
        )

        output_probes: list[dict[str, object]] = []
        for index, probe in enumerate(probes):
            ids = candidate_ids[index]
            logits_at_position = proposal_logits_at_positions[index, ids].float()
            eligible = torch.ones(actual_k, dtype=torch.bool, device=ids.device)
            if exact_dr_structural_guard is not None:
                structural = exact_dr_structural_guard.candidate_eligibility(
                    int(ids[0].item()),
                    [int(token_id) for token_id in ids.detach().cpu().tolist()],
                )
                eligible &= torch.tensor(structural, dtype=torch.bool, device=ids.device)
            if exact_dr_max_logit_regret is not None:
                eligible &= logits_at_position >= (
                    logits_at_position.max() - float(exact_dr_max_logit_regret)
                )
            eligible &= ids != int(mask_id)
            # The incumbent is the explicit no-op fallback even when it lies
            # outside a proposal-logit trust region.
            eligible[0] = True
            full_delta = full_risks[index] - full_risks[index, 0]
            frozen_delta = frozen_risks[index] - frozen_risks[index, 0]
            hidden_pool_delta = (
                hidden_pool_risks[index] - hidden_pool_risks[index, 0]
                if hidden_pool_risks is not None
                else None
            )
            preview_delta = (
                preview_risks[index] - preview_risks[index, 0]
                if preview_risks is not None
                else None
            )
            aux_full_delta = (
                aux_full_risks[index] - aux_full_risks[index, 0]
                if aux_full_risks is not None
                else None
            )
            alternative = eligible.clone()
            alternative[0] = False
            non_stop = torch.tensor(
                [int(token_id) not in stop_ids for token_id in ids.tolist()],
                dtype=torch.bool,
                device=ids.device,
            )
            valid_alt = alternative & (full_delta < -float(min_abs_gain))
            valid_non_stop_alt = valid_alt & non_stop

            def _best(mask: torch.Tensor, values: torch.Tensor) -> int | None:
                indices = mask.nonzero(as_tuple=True)[0]
                if indices.numel() == 0:
                    return None
                return int(indices[values[indices].argmin()].item())

            full_best = _best(alternative, full_risks[index])
            frozen_best = _best(alternative, frozen_risks[index])
            hidden_pool_best = (
                _best(alternative, hidden_pool_risks[index])
                if hidden_pool_risks is not None
                else None
            )
            preview_best = (
                _best(alternative, preview_risks[index])
                if preview_risks is not None
                else None
            )
            aux_full_best = (
                _best(alternative, aux_full_risks[index])
                if aux_full_risks is not None
                else None
            )
            rescue_best = _best(valid_alt, full_risks[index])
            rescue_non_stop_best = _best(valid_non_stop_alt, full_risks[index])
            aux_supports_primary_repair = (
                rescue_non_stop_best is not None
                and aux_full_delta is not None
                and float(aux_full_delta[rescue_non_stop_best].item())
                < -float(veto_min_gain)
            )
            event = probe["event"]
            output_probes.append(
                {
                    "pool": str(probe["pool"]),
                    "delay": str(probe["delay"]),
                    "position": int(probe["position"]),
                    "response_position": int(probe["position"]) - prompt_len,
                    "matched_target_position": int(event.position),
                    "matched_target_response_position": int(event.position) - prompt_len,
                    "commit_step": int(event.commit_step),
                    "block_index": int(event.block_index),
                    "trigger_base_risk": float(event.trigger_base_risk),
                    "trigger_min_delta": float(event.trigger_min_delta),
                    "trigger_candidate_deltas": list(event.trigger_candidate_deltas),
                    "incumbent_token_id": int(ids[0].item()),
                    "candidate_token_ids": [int(value) for value in ids.tolist()],
                    "candidate_logits": [float(value) for value in logits_at_position.tolist()],
                    "eligible": [bool(value) for value in eligible.tolist()],
                    "candidate_is_stop": [not bool(value) for value in non_stop.tolist()],
                    "frozen_risks": [float(value) for value in frozen_risks[index].tolist()],
                    "full_risks": [float(value) for value in full_risks[index].tolist()],
                    "frozen_delta_from_incumbent": [
                        float(value) for value in frozen_delta.tolist()
                    ],
                    "full_delta_from_incumbent": [
                        float(value) for value in full_delta.tolist()
                    ],
                    "hidden_pool_risks": (
                        None
                        if hidden_pool_risks is None
                        else [float(value) for value in hidden_pool_risks[index].tolist()]
                    ),
                    "hidden_pool_delta_from_incumbent": (
                        None
                        if hidden_pool_delta is None
                        else [float(value) for value in hidden_pool_delta.tolist()]
                    ),
                    "preview_risks": (
                        None
                        if preview_risks is None
                        else [float(value) for value in preview_risks[index].tolist()]
                    ),
                    "preview_delta_from_incumbent": (
                        None
                        if preview_delta is None
                        else [float(value) for value in preview_delta.tolist()]
                    ),
                    "aux_full_risks": (
                        None
                        if aux_full_risks is None
                        else [float(value) for value in aux_full_risks[index].tolist()]
                    ),
                    "aux_frozen_risks": (
                        None
                        if aux_frozen_risks is None
                        else [float(value) for value in aux_frozen_risks[index].tolist()]
                    ),
                    "aux_hidden_pool_risks": (
                        None
                        if aux_hidden_pool_risks is None
                        else [
                            float(value)
                            for value in aux_hidden_pool_risks[index].tolist()
                        ]
                    ),
                    "aux_preview_risks": (
                        None
                        if aux_preview_risks is None
                        else [float(value) for value in aux_preview_risks[index].tolist()]
                    ),
                    "aux_full_delta_from_incumbent": (
                        None
                        if aux_full_delta is None
                        else [float(value) for value in aux_full_delta.tolist()]
                    ),
                    "full_best_alternative_index": full_best,
                    "frozen_best_alternative_index": frozen_best,
                    "hidden_pool_best_alternative_index": hidden_pool_best,
                    "preview_best_alternative_index": preview_best,
                    "aux_full_best_alternative_index": aux_full_best,
                    "primary_repair_index": rescue_non_stop_best,
                    "aux_supports_primary_repair": aux_supports_primary_repair,
                    "argmin_agreement": (
                        full_best is not None
                        and frozen_best is not None
                        and full_best == frozen_best
                    ),
                    "rescue": rescue_best is not None,
                    "rescue_index": rescue_best,
                    "rescue_non_stop": rescue_non_stop_best is not None,
                    "rescue_non_stop_index": rescue_non_stop_best,
                    "best_full_improvement": (
                        0.0
                        if rescue_best is None
                        else float(-full_delta[rescue_best].item())
                    ),
                    "best_non_stop_full_improvement": (
                        0.0
                        if rescue_non_stop_best is None
                        else float(-full_delta[rescue_non_stop_best].item())
                    ),
                }
            )

        diagnostics.append(
            {
                "schema_version": 1,
                "kind": "temporal_repair_shadow",
                "trap_event_count": len(row_events),
                "selected_trap_count": len(selected_keys),
                "selected_by_delay": {
                    label: len(events)
                    for label, events in selected_by_delay.items()
                },
                "evaluated_probe_count": len(output_probes),
                "preview_mode": preview_mode,
                "aux_veto_enabled": aux_risk_head is not None,
                "veto_min_gain": float(veto_min_gain),
                "skipped": skipped,
                "probes": output_probes,
            }
        )
    return diagnostics


@torch.no_grad()
def _run_delayed_temporal_repairs(
    model,
    *,
    x: torch.Tensor,
    events_by_row: list[list[_TemporalRepairEvent]],
    attention_mask: torch.Tensor | None,
    response_mask: torch.Tensor,
    embed_layer,
    encoder,
    polytope,
    safety_margin: float,
    num_rho_bins: int,
    prompt_len: int,
    block_length: int,
    mask_id: int,
    eta: float,
    weight_schedule: str,
    weight_beta: float,
    topk: int,
    budget: int,
    min_abs_gain: float,
    selection: str,
    replacement_policy: str,
    stop_token_ids: tuple[int, ...],
    exact_dr_max_logit_regret: float | None,
    exact_dr_structural_guard,
    logits_eos_inf: bool,
    confidence_eos_eot_inf: bool,
    aux_risk_head: AuxRiskHead | None = None,
    veto_min_gain: float = 0.0,
) -> tuple[torch.Tensor, list[list[dict[str, object]]]]:
    """Repair a small number of delayed coordinates in place.

    This is deliberately not commit deferral.  The ordinary monotone decoder
    first commits a token; only after the configured number of subsequent
    generation steps is that coordinate temporarily masked, proposed again
    with the now-richer context, and immediately recommitted.  The incumbent
    token is always candidate zero and therefore an exact no-op fallback.  An
    alternative is accepted only when its directly evaluated post-reveal risk
    is strictly lower.

    Repairs are sequential so every proposal sees all earlier accepted repairs.
    At function exit the mask pattern is exactly the one supplied at entry.
    """

    if selection not in {"relative_no_improvement", "matched_random"}:
        raise ValueError(
            "temporal repair selection must be one of "
            "['matched_random', 'relative_no_improvement']. "
            f"Got: {selection!r}."
        )
    if replacement_policy not in {"risk_ranked", "random_eligible"}:
        raise ValueError(
            "temporal repair replacement_policy must be one of "
            "['random_eligible', 'risk_ranked']. "
            f"Got: {replacement_policy!r}."
        )
    stop_ids = frozenset(int(token_id) for token_id in stop_token_ids)
    entry_masks = x == int(mask_id)
    diagnostics: list[list[dict[str, object]]] = [
        [] for _ in range(int(x.shape[0]))
    ]

    for row, row_events in enumerate(events_by_row):
        selected_events = sorted(
            row_events,
            key=lambda event: (
                -float(event.trigger_min_delta),
                int(event.commit_step),
                int(event.position),
            ),
        )[: int(budget)]
        used_positions: set[int] = set()
        for event in selected_events:
            state = x[row]
            visible_end = int(state.numel())
            if stop_ids:
                for position in range(prompt_len, int(state.numel())):
                    if int(state[position].item()) in stop_ids:
                        visible_end = position
                        break

            if selection == "relative_no_improvement":
                position = int(event.position)
            else:
                matched = _stable_matched_position(
                    state,
                    event=event,
                    delay_label="active_delay",
                    block_length=block_length,
                    mask_id=mask_id,
                    stop_token_ids=stop_ids,
                )
                if matched is None:
                    diagnostics[row].append(
                        {
                            "block_index": int(event.block_index),
                            "selection": selection,
                            "attempted": False,
                            "accepted": False,
                            "reason": "no_matched_random_position",
                            "matched_target_position": int(event.position),
                        }
                    )
                    continue
                position = int(matched)

            if position in used_positions:
                diagnostics[row].append(
                    {
                        "block_index": int(event.block_index),
                        "selection": selection,
                        "position": position,
                        "attempted": False,
                        "accepted": False,
                        "reason": "duplicate_position",
                        "matched_target_position": int(event.position),
                    }
                )
                continue
            used_positions.add(position)
            if position >= visible_end:
                diagnostics[row].append(
                    {
                        "block_index": int(event.block_index),
                        "selection": selection,
                        "position": position,
                        "attempted": False,
                        "accepted": False,
                        "reason": "position_at_or_after_stop",
                        "matched_target_position": int(event.position),
                    }
                )
                continue
            if int(state[position].item()) == int(mask_id):
                diagnostics[row].append(
                    {
                        "block_index": int(event.block_index),
                        "selection": selection,
                        "position": position,
                        "attempted": False,
                        "accepted": False,
                        "reason": "position_still_masked",
                        "matched_target_position": int(event.position),
                    }
                )
                continue

            incumbent = int(state[position].item())
            proposal_state = state.unsqueeze(0).clone()
            proposal_state[0, position] = int(mask_id)
            row_attention = _repeat_optional_mask(attention_mask, row, 1)
            fallback_logits, proposal_hidden = _forward_llada_hidden_without_lm_head(
                model,
                embed_layer(proposal_state).detach(),
                row_attention,
            )
            if fallback_logits is None:
                position_logits = _project_llada_hidden(
                    model, proposal_hidden[0, position]
                )
            else:
                position_logits = fallback_logits[0, position]
            position_logits = position_logits.float()
            if logits_eos_inf and position_logits.numel() > 126081:
                position_logits[126081] = -torch.inf
            if confidence_eos_eot_inf and position_logits.numel() > 126348:
                position_logits[126348] = -torch.inf

            candidate_ids = _repair_candidate_ids(
                position_logits,
                incumbent,
                topk,
            )
            actual_k = int(candidate_ids.numel())
            candidate_states = proposal_state.repeat(actual_k, 1)
            candidate_states[:, position] = candidate_ids
            candidate_masks = candidate_states == int(mask_id)
            _, candidate_hidden = _forward_llada_hidden_without_lm_head(
                model,
                embed_layer(candidate_states).detach(),
                _repeat_optional_mask(attention_mask, row, actual_k),
            )
            risks = _polytope_risk_from_hidden(
                candidate_hidden,
                response_mask[row : row + 1].repeat(actual_k, 1),
                candidate_masks,
                encoder,
                polytope,
                safety_margin,
                num_rho_bins,
                prompt_len,
            )
            deltas = risks - risks[0]
            aux_risks = (
                _aux_risk_from_hidden(
                    candidate_hidden,
                    response_mask[row : row + 1].repeat(actual_k, 1),
                    candidate_masks,
                    aux_risk_head,
                    safety_margin,
                    prompt_len,
                )
                if aux_risk_head is not None
                else None
            )
            aux_deltas = (
                aux_risks - aux_risks[0] if aux_risks is not None else None
            )
            candidate_logits = position_logits[candidate_ids]
            eligible = torch.ones(
                actual_k, dtype=torch.bool, device=candidate_ids.device
            )
            if exact_dr_structural_guard is not None:
                structural = exact_dr_structural_guard.candidate_eligibility(
                    incumbent,
                    [int(token_id) for token_id in candidate_ids.detach().cpu().tolist()],
                )
                eligible &= torch.tensor(
                    structural, dtype=torch.bool, device=candidate_ids.device
                )
            if exact_dr_max_logit_regret is not None:
                eligible &= candidate_logits >= (
                    candidate_logits.max() - float(exact_dr_max_logit_regret)
                )
            candidate_is_stop = torch.tensor(
                [int(token_id) in stop_ids for token_id in candidate_ids.tolist()],
                dtype=torch.bool,
                device=candidate_ids.device,
            )
            candidate_is_mask = candidate_ids == int(mask_id)
            # Incumbent is the rollback-safe no-op even when outside a trust
            # region or (pathologically) itself a stop token.
            eligible &= ~(candidate_is_stop | candidate_is_mask)
            eligible[0] = True

            repair_rho = float(
                (proposal_state[:, prompt_len:] == int(mask_id))
                .float()
                .mean()
                .item()
            )
            repair_weight = _compute_weight(
                repair_rho, weight_schedule, weight_beta
            )
            if replacement_policy == "risk_ranked":
                scores = candidate_logits - float(eta) * float(repair_weight) * deltas
                scores = scores.masked_fill(~eligible, -torch.inf)
                selected_index = int(scores.argmax().item())
            else:
                selected_index = _stable_random_eligible_candidate(
                    event=event,
                    position=position,
                    candidate_ids=candidate_ids,
                    eligible=eligible,
                )
            accepted = bool(
                selected_index != 0
                and float(deltas[selected_index].item()) < -float(min_abs_gain)
            )
            aux_supports_selected = (
                selected_index != 0
                and aux_deltas is not None
                and float(aux_deltas[selected_index].item())
                < -float(veto_min_gain)
            )
            if accepted:
                x[row, position] = candidate_ids[selected_index]

            diagnostics[row].append(
                {
                    "block_index": int(event.block_index),
                    "selection": selection,
                    "replacement_policy": replacement_policy,
                    "position": position,
                    "response_position": position - prompt_len,
                    "matched_target_position": int(event.position),
                    "matched_target_response_position": int(event.position)
                    - prompt_len,
                    "commit_step": int(event.commit_step),
                    "trigger_base_risk": float(event.trigger_base_risk),
                    "trigger_min_delta": float(event.trigger_min_delta),
                    "attempted": True,
                    "accepted": accepted,
                    "reason": "accepted" if accepted else "rollback",
                    "incumbent_token_id": incumbent,
                    "selected_token_id": int(candidate_ids[selected_index].item()),
                    "candidate_token_ids": [
                        int(value) for value in candidate_ids.tolist()
                    ],
                    "candidate_logits": [
                        float(value) for value in candidate_logits.tolist()
                    ],
                    "candidate_is_stop": [
                        bool(value) for value in candidate_is_stop.tolist()
                    ],
                    "candidate_is_mask": [
                        bool(value) for value in candidate_is_mask.tolist()
                    ],
                    "eligible": [bool(value) for value in eligible.tolist()],
                    "full_risks": [float(value) for value in risks.tolist()],
                    "full_delta_from_incumbent": [
                        float(value) for value in deltas.tolist()
                    ],
                    "selected_full_delta": float(deltas[selected_index].item()),
                    "aux_full_risks": (
                        None
                        if aux_risks is None
                        else [float(value) for value in aux_risks.tolist()]
                    ),
                    "aux_full_delta_from_incumbent": (
                        None
                        if aux_deltas is None
                        else [float(value) for value in aux_deltas.tolist()]
                    ),
                    "aux_supports_selected": aux_supports_selected,
                    "veto_min_gain": float(veto_min_gain),
                    "repair_rho": repair_rho,
                    "repair_weight": float(repair_weight),
                }
            )

    if not torch.equal(x == int(mask_id), entry_masks):
        raise RuntimeError("delayed temporal repair changed the live mask pattern")
    return x, diagnostics


def _block_end_generator_seed(
    seed: int,
    event: _TemporalRepairEvent,
    span_start: int,
    span_end: int,
) -> int:
    """Stable seed for an isolated block-end proposal stream."""

    mixed = int(seed) & 0x7FFFFFFFFFFFFFFF
    for value in (
        event.row,
        event.block_index,
        event.commit_step,
        event.position,
        event.committed_token_id,
        span_start,
        span_end,
    ):
        mixed = (
            mixed * 6_364_136_223_846_793_005
            + int(value)
            + 1_442_695_040_888_963_407
        ) & 0x7FFFFFFFFFFFFFFF
    return mixed


@torch.no_grad()
def _block_end_span_candidate(
    model,
    *,
    state: torch.Tensor,
    row_attention: torch.Tensor | None,
    event: _TemporalRepairEvent,
    prompt_len: int,
    block_length: int,
    mask_id: int,
    radius: int,
    micro_steps: int,
    temperature: float,
    seed: int,
    stop_token_ids: frozenset[int],
    exact_dr_structural_guard,
    logits_eos_inf: bool,
    confidence_eos_eot_inf: bool,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Produce one bounded, keyed low-confidence span re-denoising candidate."""

    block_start = int(prompt_len) + int(event.block_index) * int(block_length)
    block_end = min(block_start + int(block_length), int(state.numel()))
    visible_end = _terminal_visible_end(
        state,
        prompt_len=prompt_len,
        stop_token_ids=stop_token_ids,
    )
    span_start = max(block_start, int(event.position) - int(radius))
    span_end = min(block_end, visible_end, int(event.position) + int(radius) + 1)
    if span_start >= span_end:
        return state.clone(), {
            "attempted": False,
            "reason": "empty_or_invisible_span",
            "span_start": int(span_start),
            "span_end": int(span_end),
            "micro_transitions": [],
        }

    candidate = state.clone()
    original_tokens = state[span_start:span_end].clone()
    candidate[span_start:span_end] = int(mask_id)
    span_length = int(span_end - span_start)
    steps = min(max(1, int(micro_steps)), span_length)
    span_mask = torch.ones((1, span_length), dtype=torch.bool, device=state.device)
    reveal_schedule = get_num_transfer_tokens(span_mask, steps)[0]
    generator = torch.Generator(device=state.device)
    generator.manual_seed(
        _block_end_generator_seed(seed, event, span_start, span_end)
    )
    transitions: list[dict[str, object]] = []

    for micro_step in range(steps):
        active_positions = (
            candidate[span_start:span_end] == int(mask_id)
        ).nonzero(as_tuple=True)[0] + int(span_start)
        if active_positions.numel() == 0:
            break
        fallback_logits, hidden = _forward_llada_hidden_without_lm_head(
            model,
            model.get_input_embeddings()(candidate.unsqueeze(0)).detach(),
            row_attention,
        )
        if fallback_logits is None:
            position_logits = _project_llada_hidden(
                model, hidden[0, active_positions]
            ).float()
        else:
            position_logits = fallback_logits[0, active_positions].float()
        if logits_eos_inf and position_logits.shape[-1] > 126081:
            position_logits[:, 126081] = -torch.inf
        if confidence_eos_eot_inf and position_logits.shape[-1] > 126348:
            position_logits[:, 126348] = -torch.inf
        if position_logits.shape[-1] > int(mask_id):
            position_logits[:, int(mask_id)] = -torch.inf
        if stop_token_ids:
            stop_index = torch.tensor(
                sorted(stop_token_ids), dtype=torch.long, device=state.device
            )
            stop_index = stop_index[stop_index < position_logits.shape[-1]]
            if stop_index.numel() > 0:
                position_logits[:, stop_index] = -torch.inf

        sampled: list[int] = []
        confidences: list[float] = []
        for local_row, position_tensor in enumerate(active_positions):
            position = int(position_tensor.item())
            logits_row = position_logits[local_row]
            noise = torch.rand(
                logits_row.shape,
                dtype=torch.float64,
                device=logits_row.device,
                generator=generator,
            )
            sampled_token = int(
                _gumbel_argmax_logspace(
                    logits_row, float(temperature), noise=noise
                )
            )
            incumbent = int(original_tokens[position - span_start].item())
            if exact_dr_structural_guard is not None:
                eligible = exact_dr_structural_guard.candidate_eligibility(
                    incumbent, [incumbent, sampled_token]
                )
                if not bool(eligible[1]):
                    sampled_token = incumbent
            sampled.append(sampled_token)
            confidences.append(
                float(F.softmax(logits_row, dim=-1)[sampled_token].item())
            )

        reveal_count = min(
            int(reveal_schedule[micro_step].item()), len(sampled)
        )
        order = sorted(
            range(len(sampled)),
            key=lambda index: (
                -confidences[index],
                int(active_positions[index].item()),
            ),
        )[:reveal_count]
        revealed_positions: list[int] = []
        revealed_tokens: list[int] = []
        for index in order:
            position = int(active_positions[index].item())
            candidate[position] = int(sampled[index])
            revealed_positions.append(position)
            revealed_tokens.append(int(sampled[index]))
        transitions.append(
            {
                "micro_step": int(micro_step),
                "masked_before": int(active_positions.numel()),
                "revealed_positions": revealed_positions,
                "revealed_token_ids": revealed_tokens,
            }
        )

    if bool((candidate[span_start:span_end] == int(mask_id)).any()):
        raise RuntimeError("block-end span cycle left a residual mask")
    return candidate, {
        "attempted": True,
        "reason": "candidate_complete",
        "span_start": int(span_start),
        "span_end": int(span_end),
        "span_response_start": int(span_start) - int(prompt_len),
        "span_response_end": int(span_end) - int(prompt_len),
        "micro_transitions": transitions,
    }


@torch.no_grad()
def _run_block_end_temporal_repairs(
    model,
    *,
    x: torch.Tensor,
    events_by_row: list[list[_TemporalRepairEvent]],
    attention_mask: torch.Tensor | None,
    response_mask: torch.Tensor,
    embed_layer,
    encoder,
    polytope,
    safety_margin: float,
    num_rho_bins: int,
    prompt_len: int,
    block_length: int,
    mask_id: int,
    strategy: str,
    topk: int,
    min_abs_gain: float,
    max_batch_rows: int,
    stop_token_ids: tuple[int, ...],
    exact_dr_max_logit_regret: float | None,
    exact_dr_structural_guard,
    logits_eos_inf: bool,
    confidence_eos_eot_inf: bool,
    span_radius: int,
    micro_steps: int,
    temperature: float,
    seed: int,
    score_rule: str,
    beta: float | None,
    beta_scale: float,
    position_prior: str,
    mu0_support: str,
) -> tuple[torch.Tensor, list[list[dict[str, object]]]]:
    """Synchronously revisit one strongest trap before the next block starts."""

    stop_ids = frozenset(int(token_id) for token_id in stop_token_ids)
    entry_masks = x == int(mask_id)
    diagnostics: list[list[dict[str, object]]] = [
        [] for _ in range(int(x.shape[0]))
    ]
    for row, row_events in enumerate(events_by_row):
        if not row_events:
            continue
        visible_end = _terminal_visible_end(
            x[row], prompt_len=prompt_len, stop_token_ids=stop_ids
        )
        eligible_events = [
            item
            for item in row_events
            if int(prompt_len) <= int(item.position) < int(visible_end)
            and int(x[row, int(item.position)].item()) != int(mask_id)
        ]
        if not eligible_events:
            diagnostics[row].append(
                {
                    "block_index": int(row_events[0].block_index),
                    "strategy": str(strategy),
                    "attempted": False,
                    "accepted": False,
                    "reason": "no_visible_trap_position",
                }
            )
            continue
        event = sorted(
            eligible_events,
            key=lambda item: (
                -float(item.trigger_min_delta),
                int(item.commit_step),
                int(item.position),
            ),
        )[0]
        incumbent = x[row].clone()
        row_attention = _repeat_optional_mask(attention_mask, row, 1)
        if strategy == "coordinate":
            revised, rows, revised_risk, trajectory, _audit = (
                _terminal_coordinate_descent(
                    model,
                    state=incumbent,
                    positions=[int(event.position)],
                    row_attention=row_attention,
                    response_mask=response_mask[row : row + 1],
                    embed_layer=embed_layer,
                    encoder=encoder,
                    polytope=polytope,
                    safety_margin=safety_margin,
                    num_rho_bins=num_rho_bins,
                    prompt_len=prompt_len,
                    mask_id=mask_id,
                    topk=topk,
                    rounds=1,
                    min_abs_gain=min_abs_gain,
                    score_mode="raw_risk",
                    max_batch_rows=max_batch_rows,
                    stop_token_ids=stop_ids,
                    exact_dr_max_logit_regret=exact_dr_max_logit_regret,
                    exact_dr_structural_guard=exact_dr_structural_guard,
                    logits_eos_inf=logits_eos_inf,
                    confidence_eos_eot_inf=confidence_eos_eot_inf,
                    aux_risk_head=None,
                    veto_min_gain=0.0,
                    veto_rule="strict_decrease",
                    veto_tolerance=0.0,
                    score_rule=score_rule,
                    beta=beta,
                    beta_scale=beta_scale,
                    position_prior=position_prior,
                    mu0_support=mu0_support,
                    candidate_audit=False,
                    seed=seed,
                )
            )
            accepted = not torch.equal(revised, incumbent)
            if accepted:
                x[row] = revised
            details: dict[str, object] = {
                "coordinate_rows": rows,
                "trajectory": trajectory,
                "risk_after": float(revised_risk),
            }
        elif strategy == "span_cycle":
            candidate, details = _block_end_span_candidate(
                model,
                state=incumbent,
                row_attention=row_attention,
                event=event,
                prompt_len=prompt_len,
                block_length=block_length,
                mask_id=mask_id,
                radius=span_radius,
                micro_steps=micro_steps,
                temperature=temperature,
                seed=seed,
                stop_token_ids=stop_ids,
                exact_dr_structural_guard=exact_dr_structural_guard,
                logits_eos_inf=logits_eos_inf,
                confidence_eos_eot_inf=confidence_eos_eot_inf,
            )
            if not bool(details["attempted"]):
                accepted = False
                delta = 0.0
            else:
                _risks, deltas, _fallback = (
                    _score_terminal_alternatives_with_fallback(
                        model,
                        incumbent=incumbent,
                        alternatives=candidate.unsqueeze(0),
                        row_attention=row_attention,
                        response_mask=response_mask[row : row + 1],
                        embed_layer=embed_layer,
                        encoder=encoder,
                        polytope=polytope,
                        safety_margin=safety_margin,
                        num_rho_bins=num_rho_bins,
                        prompt_len=prompt_len,
                        mask_id=mask_id,
                        score_mode="raw_risk",
                        max_batch_rows=max_batch_rows,
                    )
                )
                delta = float(deltas[0].item())
                accepted = delta < -float(min_abs_gain)
                if accepted:
                    x[row] = candidate
            details["selected_raw_risk_delta"] = float(delta)
            details["changed_token_count"] = int(
                (candidate != incumbent).sum().item()
            )
        else:
            raise ValueError(f"unknown block-end strategy: {strategy!r}")

        diagnostics[row].append(
            {
                **details,
                "block_index": int(event.block_index),
                "strategy": str(strategy),
                "trigger_position": int(event.position),
                "trigger_response_position": int(event.position) - int(prompt_len),
                "trigger_commit_step": int(event.commit_step),
                "trigger_min_delta": float(event.trigger_min_delta),
                "attempted": bool(details.get("attempted", True)),
                "accepted": bool(accepted),
                "reason": (
                    "accepted"
                    if accepted
                    else str(details.get("reason", "rollback"))
                    if not bool(details.get("attempted", True))
                    else "rollback"
                ),
            }
        )

    if not torch.equal(x == int(mask_id), entry_masks):
        raise RuntimeError("block-end temporal repair changed the live mask pattern")
    return x, diagnostics


def _terminal_visible_end(
    state: torch.Tensor,
    *,
    prompt_len: int,
    stop_token_ids: frozenset[int],
) -> int:
    visible_end = int(state.numel())
    for position in range(int(prompt_len), visible_end):
        if int(state[position].item()) in stop_token_ids:
            return position
    return visible_end


def _rank_terminal_event_positions(
    events: list[_TemporalRepairEvent],
    *,
    prompt_len: int,
    visible_end: int,
) -> list[int]:
    """Unique calibrated trap positions ordered by the strongest event."""

    best: dict[int, tuple[float, int]] = {}
    for event in events:
        position = int(event.position)
        if position < int(prompt_len) or position >= int(visible_end):
            continue
        key = (float(event.trigger_min_delta), -int(event.commit_step))
        if position not in best or key > best[position]:
            best[position] = key
    return sorted(
        best,
        key=lambda position: (
            -best[position][0],
            -best[position][1],
            position,
        ),
    )


def _terminal_candidate_eligibility(
    *,
    candidate_ids: torch.Tensor,
    candidate_logits: torch.Tensor,
    incumbent: int,
    mask_id: int,
    stop_token_ids: frozenset[int],
    exact_dr_max_logit_regret: float | None,
    exact_dr_structural_guard,
) -> torch.Tensor:
    eligible = torch.ones(
        int(candidate_ids.numel()),
        dtype=torch.bool,
        device=candidate_ids.device,
    )
    if exact_dr_structural_guard is not None:
        structural = exact_dr_structural_guard.candidate_eligibility(
            int(incumbent),
            [int(token_id) for token_id in candidate_ids.detach().cpu().tolist()],
        )
        eligible &= torch.tensor(
            structural,
            dtype=torch.bool,
            device=candidate_ids.device,
        )
    if exact_dr_max_logit_regret is not None:
        eligible &= candidate_logits >= (
            candidate_logits.max() - float(exact_dr_max_logit_regret)
        )
    blocked = candidate_ids == int(mask_id)
    if stop_token_ids:
        blocked |= torch.tensor(
            [int(token_id) in stop_token_ids for token_id in candidate_ids.tolist()],
            dtype=torch.bool,
            device=candidate_ids.device,
        )
    eligible &= ~blocked
    # Candidate zero is always the incumbent and therefore the exact fallback.
    eligible[0] = True
    return eligible


@torch.no_grad()
def _score_terminal_states(
    model,
    *,
    states: torch.Tensor,
    row_attention: torch.Tensor | None,
    response_mask: torch.Tensor,
    embed_layer,
    encoder,
    polytope,
    safety_margin: float,
    num_rho_bins: int,
    prompt_len: int,
    mask_id: int,
    score_mode: str,
    max_batch_rows: int,
) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    for start in range(0, int(states.shape[0]), int(max_batch_rows)):
        chunk = states[start : start + int(max_batch_rows)]
        _, hidden = _forward_llada_hidden_without_lm_head(
            model,
            embed_layer(chunk).detach(),
            (
                None
                if row_attention is None
                else row_attention.repeat(int(chunk.shape[0]), 1)
            ),
        )
        outputs.append(
            _terminal_risk_from_hidden(
                hidden,
                response_mask.repeat(int(chunk.shape[0]), 1),
                chunk == int(mask_id),
                encoder,
                polytope,
                safety_margin,
                num_rho_bins,
                prompt_len,
                score_mode=score_mode,
            )
        )
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def _score_terminal_aux_states(
    model,
    *,
    states: torch.Tensor,
    row_attention: torch.Tensor | None,
    response_mask: torch.Tensor,
    embed_layer,
    aux_risk_head: AuxRiskHead,
    safety_margin: float,
    prompt_len: int,
    mask_id: int,
    max_batch_rows: int,
) -> torch.Tensor:
    """Score complete terminal states with an independent veto head."""

    outputs: list[torch.Tensor] = []
    for start in range(0, int(states.shape[0]), int(max_batch_rows)):
        chunk = states[start : start + int(max_batch_rows)]
        _, hidden = _forward_llada_hidden_without_lm_head(
            model,
            embed_layer(chunk).detach(),
            (
                None
                if row_attention is None
                else row_attention.repeat(int(chunk.shape[0]), 1)
            ),
        )
        outputs.append(
            _aux_risk_from_hidden(
                hidden,
                response_mask.repeat(int(chunk.shape[0]), 1),
                chunk == int(mask_id),
                aux_risk_head,
                safety_margin,
                prompt_len,
            )
        )
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def _score_terminal_alternatives_with_fallback(
    model,
    *,
    incumbent: torch.Tensor,
    alternatives: torch.Tensor,
    max_batch_rows: int,
    **score_kwargs,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Score alternatives against an in-batch copy of the incumbent.

    Candidate sets can exceed ``max_batch_rows``.  Merely prepending the
    incumbent once does not then provide an exact fallback: candidates in a
    later (or short final) chunk can see slightly different bf16 GEMM
    numerics.  Repeat candidate zero in every chunk and compare *deltas within
    that chunk*.  The returned tensors are alternative absolute scores,
    exact in-chunk deltas, and the matching incumbent scores.
    """

    if int(max_batch_rows) < 2:
        raise ValueError(
            "terminal repair batch_size must be >= 2 so each candidate "
            "chunk can include the untouched incumbent fallback"
        )
    if alternatives.ndim != 2 or int(alternatives.shape[0]) <= 0:
        raise ValueError("terminal repair requires at least one alternative")
    scores: list[torch.Tensor] = []
    deltas: list[torch.Tensor] = []
    baselines: list[torch.Tensor] = []
    alternatives_per_chunk = int(max_batch_rows) - 1
    for start in range(0, int(alternatives.shape[0]), alternatives_per_chunk):
        chunk = alternatives[start : start + alternatives_per_chunk]
        comparison = torch.cat([incumbent.unsqueeze(0), chunk], dim=0)
        chunk_scores = _score_terminal_states(
            model,
            states=comparison,
            max_batch_rows=int(max_batch_rows),
            **score_kwargs,
        )
        baseline = chunk_scores[0]
        scores.append(chunk_scores[1:])
        deltas.append(chunk_scores[1:] - baseline)
        baselines.append(baseline.expand(int(chunk.shape[0])))
    return (
        torch.cat(scores, dim=0),
        torch.cat(deltas, dim=0),
        torch.cat(baselines, dim=0),
    )


@torch.no_grad()
def _score_terminal_aux_alternatives_with_fallback(
    model,
    *,
    incumbent: torch.Tensor,
    alternatives: torch.Tensor,
    max_batch_rows: int,
    **score_kwargs,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Aux-head analogue of exact in-batch terminal fallback scoring."""

    if int(max_batch_rows) < 2:
        raise ValueError(
            "terminal repair batch_size must be >= 2 so each candidate "
            "chunk can include the untouched incumbent fallback"
        )
    if alternatives.ndim != 2 or int(alternatives.shape[0]) <= 0:
        raise ValueError("terminal repair requires at least one alternative")
    scores: list[torch.Tensor] = []
    deltas: list[torch.Tensor] = []
    baselines: list[torch.Tensor] = []
    alternatives_per_chunk = int(max_batch_rows) - 1
    for start in range(0, int(alternatives.shape[0]), alternatives_per_chunk):
        chunk = alternatives[start : start + alternatives_per_chunk]
        comparison = torch.cat([incumbent.unsqueeze(0), chunk], dim=0)
        chunk_scores = _score_terminal_aux_states(
            model,
            states=comparison,
            max_batch_rows=int(max_batch_rows),
            **score_kwargs,
        )
        baseline = chunk_scores[0]
        scores.append(chunk_scores[1:])
        deltas.append(chunk_scores[1:] - baseline)
        baselines.append(baseline.expand(int(chunk.shape[0])))
    return (
        torch.cat(scores, dim=0),
        torch.cat(deltas, dim=0),
        torch.cat(baselines, dim=0),
    )


def _terminal_aux_admissible(
    aux_deltas: torch.Tensor,
    *,
    rule: str,
    min_gain: float,
    tolerance: float,
) -> torch.Tensor:
    """Return the auxiliary-head half of terminal acceptance.

    ``strict_decrease`` is the original consensus policy. ``nonincrease`` is
    an asymmetric veto: the primary head still has to improve strictly, while
    the auxiliary head rejects only candidates it scores as worse beyond a
    small non-negative numerical tolerance. This matters for calibrated heads
    whose terminal control loss is exactly zero for both candidates.
    """

    if rule == "strict_decrease":
        return aux_deltas < -float(min_gain)
    if rule == "nonincrease":
        return aux_deltas <= float(tolerance)
    raise ValueError(
        "terminal veto rule must be one of "
        "['nonincrease', 'strict_decrease']. "
        f"Got: {rule!r}."
    )


def _terminal_uniform(seed: int, *values: int) -> float:
    """Stable SplitMix64 uniform that never consumes the live sampler RNG."""

    mask = 0xFFFFFFFFFFFFFFFF
    mixed = int(seed) & mask
    for value in values:
        mixed = (mixed + int(value) + 0x9E3779B97F4A7C15) & mask
        mixed = ((mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9) & mask
        mixed = ((mixed ^ (mixed >> 27)) * 0x94D049BB133111EB) & mask
        mixed ^= mixed >> 31
    # Open interval (0, 1), represented with 53 deterministic mantissa bits.
    return (((mixed >> 11) & ((1 << 53) - 1)) + 0.5) / float(1 << 53)


def _terminal_state_signature(state: torch.Tensor) -> int:
    mixed = 0
    for index, token_id in enumerate(state.detach().cpu().tolist()):
        mixed ^= ((index + 1) * (int(token_id) + 1) * 1_000_003) & 0xFFFFFFFFFFFFFFFF
        mixed = ((mixed << 11) | (mixed >> 53)) & 0xFFFFFFFFFFFFFFFF
    return mixed


@dataclass(frozen=True)
class _TerminalCandidateMeta:
    """Proposal-side quantities for one evaluated terminal alternative."""

    position: int
    token_id: int
    proposal_logit: float
    proposal_logit_regret: float
    incumbent_token_id: int
    incumbent_logit: float
    full_shortlist_lse: float
    incumbent_base_rank: int
    incumbent_base_logprob: float


def _select_terminal_action(
    *,
    rule: str,
    beta: float | None,
    beta_scale: float,
    mu0_support: str,
    candidate_meta: list[_TerminalCandidateMeta],
    exact_deltas: torch.Tensor,
    primary_valid: torch.Tensor,
    valid_alternatives: torch.Tensor,
    position_info: dict[int, dict[str, float | int]],
    round_index: int,
    seed: int,
    state_signature: int,
) -> dict[str, object]:
    """Choose one terminal edit or an explicit incumbent no-op.

    ``risk_only`` reproduces the historical best-risk response exactly.  The
    finite-beta rules instead score the joint ``(position, token)`` action,
    including one incumbent action per position.  Keyed Gumbel noise is local
    to ``tilted_sample`` and never consumes the decoder RNG stream.
    """

    normalized_rule = str(rule).lower()
    if normalized_rule not in {"risk_only", "soft_map", "tilted_sample"}:
        raise ValueError(
            "terminal score rule must be one of "
            "['risk_only', 'soft_map', 'tilted_sample']"
        )
    normalized_support = str(mu0_support).lower()
    if normalized_support not in {"eligible_only", "full_shortlist"}:
        raise ValueError(
            "terminal mu0 support must be one of "
            "['eligible_only', 'full_shortlist']"
        )
    if len(candidate_meta) != int(exact_deltas.numel()):
        raise ValueError("terminal candidate metadata/delta lengths differ")
    if primary_valid.shape != exact_deltas.shape or (
        valid_alternatives.shape != exact_deltas.shape
    ):
        raise ValueError("terminal candidate validity tensors have wrong shape")

    has_valid = bool(valid_alternatives.any().item())
    risk_only_valid_index = (
        int(
            exact_deltas.masked_fill(~valid_alternatives, torch.inf)
            .argmin()
            .item()
        )
        if has_valid
        else None
    )
    # Preserve the historical diagnostic choice when no alternative improves.
    risk_only_index = (
        int(risk_only_valid_index)
        if risk_only_valid_index is not None
        else int(exact_deltas.argmin().item())
    )
    risk_meta = candidate_meta[risk_only_index]

    base_result: dict[str, object] = {
        "selected_alternative_index": risk_only_index,
        "accepted": bool(valid_alternatives[risk_only_index].item()),
        "incumbent_won": False,
        "incumbent_position": None,
        "selected_action_score": None,
        "risk_only_valid_index": risk_only_valid_index,
        "risk_only_would_select_position": (
            None
            if risk_only_valid_index is None
            else int(candidate_meta[risk_only_valid_index].position)
        ),
        "risk_only_would_select_token": (
            None
            if risk_only_valid_index is None
            else int(candidate_meta[risk_only_valid_index].token_id)
        ),
        "rules_agree": normalized_rule == "risk_only",
        "n_eligible_candidates": int(valid_alternatives.sum().item()),
        "risk_only_diagnostic_position": int(risk_meta.position),
        "risk_only_diagnostic_token": int(risk_meta.token_id),
    }
    if normalized_rule == "risk_only":
        return base_result

    if beta is None:
        raise ValueError(f"terminal score rule {normalized_rule!r} requires beta")
    effective_beta = float(beta) * float(beta_scale)
    if not math.isfinite(effective_beta) or effective_beta < 0.0:
        raise ValueError("terminal effective beta must be finite and >= 0")

    eligible_logits: dict[int, list[float]] = {
        int(position): [float(info["incumbent_logit"])]
        for position, info in position_info.items()
    }
    for index, meta in enumerate(candidate_meta):
        if bool(primary_valid[index].item()):
            eligible_logits[int(meta.position)].append(float(meta.proposal_logit))
    eligible_lse = {
        position: float(torch.logsumexp(torch.tensor(values), dim=0).item())
        for position, values in eligible_logits.items()
    }

    # Stable position-major ordering makes exact ties deterministic.  The
    # incumbent is first at each position, followed by evaluated alternatives
    # in their existing proposal order.
    candidate_indices_by_position: dict[int, list[int]] = {
        int(position): [] for position in position_info
    }
    for index, meta in enumerate(candidate_meta):
        candidate_indices_by_position[int(meta.position)].append(index)

    actions: list[tuple[int | None, int, int, float]] = []
    for position in sorted(position_info):
        info = position_info[position]
        lse = (
            float(info["full_shortlist_lse"])
            if normalized_support == "full_shortlist"
            else float(eligible_lse[position])
        )
        incumbent_token = int(info["incumbent_token_id"])
        incumbent_score = float(info["incumbent_logit"]) - lse
        actions.append((None, position, incumbent_token, incumbent_score))
        for index in candidate_indices_by_position[position]:
            if not bool(valid_alternatives[index].item()):
                continue
            meta = candidate_meta[index]
            score = (
                float(meta.proposal_logit)
                - lse
                - effective_beta * float(exact_deltas[index].item())
            )
            actions.append((index, position, int(meta.token_id), score))

    if not actions:
        raise RuntimeError("terminal action support unexpectedly empty")
    action_scores = torch.tensor(
        [action[3] for action in actions], dtype=torch.float64
    )
    if normalized_rule == "tilted_sample":
        uniforms = torch.tensor(
            [
                _terminal_uniform(
                    int(seed),
                    int(state_signature),
                    int(round_index),
                    int(position),
                    int(token_id),
                    int(action_index),
                )
                for action_index, (_, position, token_id, _) in enumerate(actions)
            ],
            dtype=torch.float64,
        )
        selected_action = int(
            _gumbel_argmax_logspace(
                action_scores,
                1.0,
                noise=uniforms,
            )
        )
    else:
        selected_action = int(action_scores.argmax().item())

    selected_index, position, _token_id, selected_score = actions[selected_action]
    incumbent_won = selected_index is None
    selected_valid_index = None if incumbent_won else int(selected_index)
    base_result.update(
        {
            "selected_alternative_index": selected_valid_index,
            "accepted": not incumbent_won,
            "incumbent_won": incumbent_won,
            "incumbent_position": int(position) if incumbent_won else None,
            "selected_action_score": float(selected_score),
            "rules_agree": (
                selected_valid_index is not None
                and risk_only_valid_index is not None
                and selected_valid_index == risk_only_valid_index
            )
            or (selected_valid_index is None and risk_only_valid_index is None),
            "effective_beta": effective_beta,
            "eligible_only_lse_by_position": eligible_lse,
        }
    )
    return base_result


@torch.no_grad()
def _terminal_coordinate_descent(
    model,
    *,
    state: torch.Tensor,
    positions: list[int],
    row_attention: torch.Tensor | None,
    response_mask: torch.Tensor,
    embed_layer,
    encoder,
    polytope,
    safety_margin: float,
    num_rho_bins: int,
    prompt_len: int,
    mask_id: int,
    topk: int,
    rounds: int,
    min_abs_gain: float,
    score_mode: str,
    max_batch_rows: int,
    stop_token_ids: frozenset[int],
    exact_dr_max_logit_regret: float | None,
    exact_dr_structural_guard,
    logits_eos_inf: bool,
    confidence_eos_eot_inf: bool,
    aux_risk_head: AuxRiskHead | None,
    veto_min_gain: float,
    veto_rule: str,
    veto_tolerance: float,
    trajectory_keep_fraction: float = 1.0,
    score_rule: str = "risk_only",
    beta: float | None = None,
    beta_scale: float = 1.0,
    position_prior: str = "uniform",
    mu0_support: str = "full_shortlist",
    candidate_audit: bool = False,
    seed: int = 20260816,
) -> tuple[
    torch.Tensor,
    list[dict[str, object]],
    float,
    dict[str, object],
    list[dict[str, object]],
]:
    """Greedy global coordinate descent on a complete response."""

    current = state.clone()
    current_risk = float(
        _score_terminal_states(
            model,
            states=current.unsqueeze(0),
            row_attention=row_attention,
            response_mask=response_mask,
            embed_layer=embed_layer,
            encoder=encoder,
            polytope=polytope,
            safety_margin=safety_margin,
            num_rho_bins=num_rho_bins,
            prompt_len=prompt_len,
            mask_id=mask_id,
            score_mode=score_mode,
            max_batch_rows=max_batch_rows,
        )[0].item()
    )
    rows: list[dict[str, object]] = []
    path_states = [current.clone()]
    path_cumulative_gains = [0.0]
    cumulative_gain = 0.0
    remaining = list(positions)
    candidate_audit_rows: list[dict[str, object]] = []
    normalized_score_rule = str(score_rule).lower()
    needs_action_stats = normalized_score_rule != "risk_only" or bool(
        candidate_audit
    )
    if str(position_prior).lower() != "uniform":
        raise NotImplementedError(
            "terminal position_prior='trap_severity' is reserved for a later "
            "experiment; v1 Soft-MAP freezes the prior to uniform"
        )
    for round_index in range(int(rounds)):
        if not remaining:
            break
        proposal_states = current.unsqueeze(0).repeat(len(remaining), 1)
        proposal_positions = torch.tensor(
            remaining,
            dtype=torch.long,
            device=current.device,
        )
        proposal_states[
            torch.arange(len(remaining), device=current.device),
            proposal_positions,
        ] = int(mask_id)

        proposal_logits_rows: list[torch.Tensor] = []
        for start in range(0, len(remaining), int(max_batch_rows)):
            chunk = proposal_states[start : start + int(max_batch_rows)]
            fallback_logits, proposal_hidden = _forward_llada_hidden_without_lm_head(
                model,
                embed_layer(chunk).detach(),
                (
                    None
                    if row_attention is None
                    else row_attention.repeat(int(chunk.shape[0]), 1)
                ),
            )
            local_positions = proposal_positions[start : start + int(chunk.shape[0])]
            row_ids = torch.arange(int(chunk.shape[0]), device=current.device)
            if fallback_logits is None:
                selected_hidden = proposal_hidden[row_ids, local_positions]
                position_logits = _project_llada_hidden(model, selected_hidden)
            else:
                position_logits = fallback_logits[row_ids, local_positions]
            proposal_logits_rows.extend(position_logits.float().unbind(0))

        candidate_states: list[torch.Tensor] = []
        candidate_meta: list[_TerminalCandidateMeta] = []
        position_info: dict[int, dict[str, float | int]] = {}
        for position, position_logits in zip(remaining, proposal_logits_rows):
            position_logits = position_logits.clone()
            if logits_eos_inf and position_logits.numel() > 126081:
                position_logits[126081] = -torch.inf
            if confidence_eos_eot_inf and position_logits.numel() > 126348:
                position_logits[126348] = -torch.inf
            incumbent = int(current[position].item())
            candidate_ids = _repair_candidate_ids(position_logits, incumbent, topk)
            candidate_logits = position_logits[candidate_ids]
            incumbent_logit = (
                float(position_logits[incumbent].item())
                if needs_action_stats
                else 0.0
            )
            full_shortlist_lse = (
                float(torch.logsumexp(candidate_logits.float(), dim=0).item())
                if needs_action_stats
                else 0.0
            )
            incumbent_base_rank = (
                int((position_logits > position_logits[incumbent]).sum().item())
                + 1
                if candidate_audit
                else -1
            )
            incumbent_base_logprob = (
                float(
                    (
                        position_logits[incumbent]
                        - torch.logsumexp(position_logits.float(), dim=0)
                    ).item()
                )
                if candidate_audit
                else float("nan")
            )
            if needs_action_stats:
                position_info[int(position)] = {
                    "incumbent_token_id": incumbent,
                    "incumbent_logit": incumbent_logit,
                    "max_candidate_logit": float(candidate_logits.max().item()),
                    "full_shortlist_lse": full_shortlist_lse,
                    "incumbent_base_rank": incumbent_base_rank,
                    "incumbent_base_logprob": incumbent_base_logprob,
                }
            eligible = _terminal_candidate_eligibility(
                candidate_ids=candidate_ids,
                candidate_logits=candidate_logits,
                incumbent=incumbent,
                mask_id=mask_id,
                stop_token_ids=stop_token_ids,
                exact_dr_max_logit_regret=exact_dr_max_logit_regret,
                exact_dr_structural_guard=exact_dr_structural_guard,
            )
            max_candidate_logit = float(candidate_logits.max().item())
            for candidate_index in range(1, int(candidate_ids.numel())):
                if not bool(eligible[candidate_index].item()):
                    continue
                candidate = current.clone()
                token_id = int(candidate_ids[candidate_index].item())
                candidate[position] = token_id
                candidate_states.append(candidate)
                proposal_logit = float(candidate_logits[candidate_index].item())
                candidate_meta.append(
                    _TerminalCandidateMeta(
                        position=int(position),
                        token_id=token_id,
                        proposal_logit=proposal_logit,
                        proposal_logit_regret=max_candidate_logit - proposal_logit,
                        incumbent_token_id=incumbent,
                        incumbent_logit=incumbent_logit,
                        full_shortlist_lse=full_shortlist_lse,
                        incumbent_base_rank=incumbent_base_rank,
                        incumbent_base_logprob=incumbent_base_logprob,
                    )
                )

        if not candidate_states:
            rows.append(
                {
                    "round": round_index,
                    "attempted": False,
                    "accepted": False,
                    "reason": "no_eligible_alternative",
                    "risk_before": current_risk,
                }
            )
            break
        alternatives = torch.stack(candidate_states, dim=0)
        risks, exact_deltas, fallback_risks = (
            _score_terminal_alternatives_with_fallback(
                model,
                incumbent=current,
                alternatives=alternatives,
                row_attention=row_attention,
                response_mask=response_mask,
                embed_layer=embed_layer,
                encoder=encoder,
                polytope=polytope,
                safety_margin=safety_margin,
                num_rho_bins=num_rho_bins,
                prompt_len=prompt_len,
                mask_id=mask_id,
                score_mode=score_mode,
                max_batch_rows=max_batch_rows,
            )
        )
        aux_risks = aux_deltas = aux_fallback_risks = None
        primary_valid = exact_deltas < -float(min_abs_gain)
        valid_alternatives = primary_valid.clone()
        if aux_risk_head is not None:
            aux_risks, aux_deltas, aux_fallback_risks = (
                _score_terminal_aux_alternatives_with_fallback(
                    model,
                    incumbent=current,
                    alternatives=alternatives,
                    row_attention=row_attention,
                    response_mask=response_mask,
                    embed_layer=embed_layer,
                    aux_risk_head=aux_risk_head,
                    safety_margin=safety_margin,
                    prompt_len=prompt_len,
                    mask_id=mask_id,
                    max_batch_rows=max_batch_rows,
                )
            )
            valid_alternatives &= _terminal_aux_admissible(
                aux_deltas,
                rule=veto_rule,
                min_gain=veto_min_gain,
                tolerance=veto_tolerance,
            )
        eligible_lse_by_position: dict[int, float] = {}
        if needs_action_stats:
            for position, info in position_info.items():
                values = [float(info["incumbent_logit"])]
                values.extend(
                    float(meta.proposal_logit)
                    for index, meta in enumerate(candidate_meta)
                    if int(meta.position) == int(position)
                    and bool(primary_valid[index].item())
                )
                eligible_lse_by_position[position] = float(
                    torch.logsumexp(torch.tensor(values), dim=0).item()
                )
                info["eligible_only_lse"] = eligible_lse_by_position[position]

        selection = _select_terminal_action(
            rule=score_rule,
            beta=beta,
            beta_scale=beta_scale,
            mu0_support=mu0_support,
            candidate_meta=candidate_meta,
            exact_deltas=exact_deltas,
            primary_valid=primary_valid,
            valid_alternatives=valid_alternatives,
            position_info=position_info,
            round_index=round_index,
            seed=seed,
            state_signature=_terminal_state_signature(current),
        )
        selected_index_raw = selection["selected_alternative_index"]
        incumbent_won = bool(selection["incumbent_won"])
        if incumbent_won:
            position = int(selection["incumbent_position"])
            info = position_info[position]
            token_id = int(info["incumbent_token_id"])
            incumbent = token_id
            proposal_logit = float(info["incumbent_logit"])
            proposal_logit_regret = (
                float(info["max_candidate_logit"]) - proposal_logit
            )
            exact_delta = 0.0
            comparable_current_risk = current_risk
            best_risk = current_risk
            accepted = False
            best_alternative_index = None
        else:
            if selected_index_raw is None:
                raise RuntimeError("terminal edit selection lost its candidate index")
            best_alternative_index = int(selected_index_raw)
            meta = candidate_meta[best_alternative_index]
            position = int(meta.position)
            token_id = int(meta.token_id)
            proposal_logit = float(meta.proposal_logit)
            proposal_logit_regret = float(meta.proposal_logit_regret)
            incumbent = int(meta.incumbent_token_id)
            exact_delta = float(exact_deltas[best_alternative_index].item())
            comparable_current_risk = float(
                fallback_risks[best_alternative_index].item()
            )
            best_risk = float(risks[best_alternative_index].item())
            accepted = bool(selection["accepted"])

        if candidate_audit:
            alternatives_per_chunk = int(max_batch_rows) - 1
            for audit_position in sorted(position_info):
                info = position_info[audit_position]
                candidate_audit_rows.append(
                    {
                        "round": int(round_index),
                        "position": int(audit_position),
                        "response_position": int(audit_position) - int(prompt_len),
                        "batch_chunk_id": None,
                        "token": int(info["incumbent_token_id"]),
                        "is_incumbent": True,
                        "structural_pass": True,
                        "logit_raw": float(info["incumbent_logit"]),
                        "logit_lse_full_shortlist": float(
                            info["full_shortlist_lse"]
                        ),
                        "logit_lse_eligible_only": float(
                            info["eligible_only_lse"]
                        ),
                        "delta_logit_vs_incumbent": 0.0,
                        "delta_risk": 0.0,
                        "eligible": False,
                        "incumbent_base_rank": int(info["incumbent_base_rank"]),
                        "incumbent_base_logprob": float(
                            info["incumbent_base_logprob"]
                        ),
                    }
                )
            for index, meta in enumerate(candidate_meta):
                candidate_audit_rows.append(
                    {
                        "round": int(round_index),
                        "position": int(meta.position),
                        "response_position": int(meta.position) - int(prompt_len),
                        "batch_chunk_id": int(index // alternatives_per_chunk),
                        "token": int(meta.token_id),
                        "is_incumbent": False,
                        "structural_pass": True,
                        "logit_raw": float(meta.proposal_logit),
                        "logit_lse_full_shortlist": float(
                            meta.full_shortlist_lse
                        ),
                        "logit_lse_eligible_only": float(
                            eligible_lse_by_position[int(meta.position)]
                        ),
                        "delta_logit_vs_incumbent": float(
                            meta.proposal_logit - meta.incumbent_logit
                        ),
                        "delta_risk": float(exact_deltas[index].item()),
                        "eligible": bool(primary_valid[index].item()),
                        "incumbent_base_rank": int(meta.incumbent_base_rank),
                        "incumbent_base_logprob": float(
                            meta.incumbent_base_logprob
                        ),
                    }
                )
        aux_delta = (
            None
            if aux_deltas is None
            else None
            if best_alternative_index is None
            else float(aux_deltas[best_alternative_index].item())
        )
        aux_risk_before = (
            None
            if aux_fallback_risks is None
            else None
            if best_alternative_index is None
            else float(aux_fallback_risks[best_alternative_index].item())
        )
        aux_risk_after = (
            None
            if aux_risks is None
            else None
            if best_alternative_index is None
            else float(aux_risks[best_alternative_index].item())
        )
        rows.append(
            {
                "round": round_index,
                "attempted": True,
                "accepted": accepted,
                "reason": (
                    "accepted"
                    if accepted
                    else "incumbent_won"
                    if incumbent_won
                    else "no_endpoint_improvement"
                ),
                "position": int(position),
                "response_position": int(position) - int(prompt_len),
                "incumbent_token_id": incumbent,
                "selected_token_id": int(token_id),
                "proposal_logit": float(proposal_logit),
                "proposal_logit_regret": float(proposal_logit_regret),
                "terminal_score_rule": str(score_rule),
                "terminal_beta": None if beta is None else float(beta),
                "terminal_beta_scale": float(beta_scale),
                "terminal_mu0_support": str(mu0_support),
                "incumbent_won": incumbent_won,
                "selected_action_score": selection["selected_action_score"],
                "risk_only_would_select_position": selection[
                    "risk_only_would_select_position"
                ],
                "risk_only_would_select_token": selection[
                    "risk_only_would_select_token"
                ],
                "rules_agree": bool(selection["rules_agree"]),
                "n_eligible_candidates": int(
                    selection["n_eligible_candidates"]
                ),
                "scanned_position_count": len(remaining),
                "candidate_count": len(candidate_states) + 1,
                "alternative_candidate_count": len(candidate_states),
                "risk_before": comparable_current_risk,
                "risk_after": best_risk,
                "selected_risk_delta": exact_delta,
                "aux_veto_enabled": aux_risk_head is not None,
                "aux_veto_rule": veto_rule,
                "aux_veto_tolerance": float(veto_tolerance),
                "aux_consensus_candidate_count": int(
                    valid_alternatives.sum().item()
                ),
                "aux_risk_before": aux_risk_before,
                "aux_risk_after": aux_risk_after,
                "aux_selected_risk_delta": aux_delta,
            }
        )
        if not accepted:
            current_risk = comparable_current_risk
            break
        current = alternatives[best_alternative_index].clone()
        current_risk = best_risk
        cumulative_gain += -float(exact_delta)
        path_states.append(current.clone())
        path_cumulative_gains.append(float(cumulative_gain))
        remaining = [candidate for candidate in remaining if candidate != position]

    selected_prefix = len(path_states) - 1
    total_gain = float(path_cumulative_gains[-1])
    if total_gain > 0.0 and float(trajectory_keep_fraction) < 1.0:
        target_gain = float(trajectory_keep_fraction) * total_gain
        selected_prefix = next(
            index
            for index, gain in enumerate(path_cumulative_gains)
            if gain + 1e-15 >= target_gain
        )
    current = path_states[selected_prefix].clone()
    trajectory = {
        "keep_fraction": float(trajectory_keep_fraction),
        "provisional_edit_count": len(path_states) - 1,
        "selected_prefix_edit_count": int(selected_prefix),
        "total_gain": total_gain,
        "selected_gain": float(path_cumulative_gains[selected_prefix]),
        "selected_gain_fraction": (
            0.0
            if total_gain <= 0.0
            else float(path_cumulative_gains[selected_prefix]) / total_gain
        ),
        "cumulative_gains": [
            float(value) for value in path_cumulative_gains
        ],
    }
    return current, rows, current_risk, trajectory, candidate_audit_rows


@torch.no_grad()
def _terminal_refill_candidates(
    model,
    *,
    state: torch.Tensor,
    positions: list[int],
    row_attention: torch.Tensor | None,
    embed_layer,
    mask_id: int,
    topk: int,
    samples: int,
    temperature: float,
    seed: int,
    round_index: int,
    max_batch_rows: int,
    stop_token_ids: frozenset[int],
    exact_dr_max_logit_regret: float | None,
    exact_dr_structural_guard,
    logits_eos_inf: bool,
    confidence_eos_eot_inf: bool,
) -> torch.Tensor:
    """Generate deterministic-keyed set-infill candidates from one response."""

    candidates = state.unsqueeze(0).repeat(int(samples), 1)
    candidates[:, positions] = int(mask_id)
    signature = _terminal_state_signature(state)
    for fill_step in range(len(positions)):
        logits_chunks: list[torch.Tensor] = []
        for start in range(0, int(samples), int(max_batch_rows)):
            chunk = candidates[start : start + int(max_batch_rows)]
            logits, _ = _forward_logits_hidden_from_embeds(
                model,
                embed_layer(chunk).detach(),
                (
                    None
                    if row_attention is None
                    else row_attention.repeat(int(chunk.shape[0]), 1)
                ),
                retain_only_last_hidden=True,
            )
            logits_chunks.append(logits.float())
        logits_all = torch.cat(logits_chunks, dim=0)
        for sample_index in range(int(samples)):
            remaining = [
                position
                for position in positions
                if int(candidates[sample_index, position].item()) == int(mask_id)
            ]
            if not remaining:
                continue
            position_rows = logits_all[sample_index, remaining].clone()
            if logits_eos_inf and position_rows.shape[-1] > 126081:
                position_rows[:, 126081] = -torch.inf
            if confidence_eos_eot_inf and position_rows.shape[-1] > 126348:
                position_rows[:, 126348] = -torch.inf
            top_two = torch.topk(position_rows, k=2, dim=-1).values
            confidence_gap = top_two[:, 0] - top_two[:, 1]
            local_index = int(confidence_gap.argmax().item())
            position = int(remaining[local_index])
            position_logits = position_rows[local_index]
            incumbent = int(state[position].item())
            candidate_ids = _repair_candidate_ids(position_logits, incumbent, topk)
            candidate_logits = position_logits[candidate_ids]
            eligible = _terminal_candidate_eligibility(
                candidate_ids=candidate_ids,
                candidate_logits=candidate_logits,
                incumbent=incumbent,
                mask_id=mask_id,
                stop_token_ids=stop_token_ids,
                exact_dr_max_logit_regret=exact_dr_max_logit_regret,
                exact_dr_structural_guard=exact_dr_structural_guard,
            )
            scored = candidate_logits.masked_fill(~eligible, -torch.inf)
            noise = torch.tensor(
                [
                    _terminal_uniform(
                        seed,
                        signature,
                        round_index,
                        sample_index,
                        fill_step,
                        position,
                        int(token_id),
                    )
                    for token_id in candidate_ids.detach().cpu().tolist()
                ],
                dtype=torch.float64,
                device=scored.device,
            )
            selected = _gumbel_argmax_logspace(
                scored,
                float(temperature),
                noise=noise,
            )
            candidates[sample_index, position] = candidate_ids[selected]
    if bool((candidates[:, positions] == int(mask_id)).any()):
        raise RuntimeError("terminal set refill left selected positions masked")
    return candidates


def _terminal_projection_positions(
    repair_rows: list[dict[str, object]],
    *,
    state: torch.Tensor,
    prompt_len: int,
    visible_end: int,
    radius: int,
    max_positions: int,
    stop_token_ids: frozenset[int],
) -> list[int]:
    """Build a bounded halo around accepted terminal coordinate edits."""

    accepted = [
        int(row["position"])
        for row in repair_rows
        if bool(row.get("accepted", False)) and row.get("position") is not None
    ]
    accepted = list(dict.fromkeys(accepted))
    if not accepted or int(max_positions) <= 0:
        return []
    neighborhood: set[int] = set()
    for position in accepted:
        start = max(int(prompt_len), position - int(radius))
        end = min(int(visible_end), position + int(radius) + 1)
        neighborhood.update(range(start, end))
    neighborhood = {
        position
        for position in neighborhood
        if int(state[position].item()) not in stop_token_ids
    }
    accepted_set = set(accepted)
    ranked = sorted(
        neighborhood,
        key=lambda position: (
            0 if position in accepted_set else 1,
            min(abs(position - anchor) for anchor in accepted),
            position,
        ),
    )
    return ranked[: int(max_positions)]


@torch.no_grad()
def _terminal_mask_view_certificate(
    model,
    *,
    incumbent: torch.Tensor,
    candidate: torch.Tensor,
    row_attention: torch.Tensor | None,
    response_mask: torch.Tensor,
    embed_layer,
    encoder,
    polytope,
    safety_margin: float,
    num_rho_bins: int,
    prompt_len: int,
    visible_end: int,
    mask_id: int,
    score_mode: str,
    max_batch_rows: int,
    stop_token_ids: frozenset[int],
    mask_fractions: tuple[float, ...],
    views_per_fraction: int,
    required_fraction: float,
    tolerance: float,
    min_abs_gain: float,
    seed: int,
) -> dict[str, object]:
    """Certify one complete repair with paired views of the same risk head.

    Candidate-different coordinates stay visible. Every other response token
    is eligible for deterministic keyed masking. Risk scales are never mixed
    across rho: only within-view candidate-minus-incumbent deltas are tested.
    """

    if incumbent.shape != candidate.shape or incumbent.ndim != 1:
        raise ValueError("terminal certificate expects two equal 1-D states")

    def _paired_delta(
        incumbent_view: torch.Tensor,
        candidate_view: torch.Tensor,
    ) -> float:
        scores = _score_terminal_states(
            model,
            states=torch.stack([incumbent_view, candidate_view], dim=0),
            row_attention=row_attention,
            response_mask=response_mask,
            embed_layer=embed_layer,
            encoder=encoder,
            polytope=polytope,
            safety_margin=safety_margin,
            num_rho_bins=num_rho_bins,
            prompt_len=prompt_len,
            mask_id=mask_id,
            score_mode=score_mode,
            max_batch_rows=max(2, int(max_batch_rows)),
        )
        return float((scores[1] - scores[0]).item())

    protected = {
        int(position)
        for position in torch.nonzero(
            incumbent != candidate,
            as_tuple=False,
        ).flatten().tolist()
    }
    full_delta = _paired_delta(incumbent, candidate)
    eligible = [
        position
        for position in range(int(prompt_len), int(visible_end))
        if position not in protected
        and int(incumbent[position].item()) not in stop_token_ids
        and int(candidate[position].item()) not in stop_token_ids
    ]
    signature = _terminal_state_signature(incumbent)
    views: list[dict[str, object]] = []
    for fraction in mask_fractions:
        count = min(
            len(eligible),
            max(1, int(math.ceil(float(fraction) * len(eligible)))),
        ) if eligible else 0
        if count <= 0:
            continue
        fraction_key = int(round(float(fraction) * 1_000_000))
        for view_index in range(int(views_per_fraction)):
            ranked = sorted(
                eligible,
                key=lambda position: _terminal_uniform(
                    int(seed),
                    int(signature),
                    fraction_key,
                    int(view_index),
                    int(position),
                ),
            )
            masked_positions = ranked[:count]
            incumbent_view = incumbent.clone()
            candidate_view = candidate.clone()
            incumbent_view[masked_positions] = int(mask_id)
            candidate_view[masked_positions] = int(mask_id)
            views.append(
                {
                    "mask_fraction": float(fraction),
                    "view_index": int(view_index),
                    "mask_count": len(masked_positions),
                    "delta": _paired_delta(incumbent_view, candidate_view),
                }
            )

    passing_views = sum(
        float(view["delta"]) <= float(tolerance) for view in views
    )
    required_views = int(
        math.ceil(float(required_fraction) * len(views))
    )
    passed = bool(
        full_delta < -float(min_abs_gain)
        and passing_views >= required_views
    )
    return {
        "passed": passed,
        "full_delta": float(full_delta),
        "protected_position_count": len(protected),
        "view_count": len(views),
        "passing_view_count": int(passing_views),
        "required_view_count": int(required_views),
        "required_fraction": float(required_fraction),
        "tolerance": float(tolerance),
        "views": views,
    }


@torch.no_grad()
def _run_terminal_temporal_repairs(
    model,
    *,
    x: torch.Tensor,
    events_by_row: list[list[_TemporalRepairEvent]],
    attention_mask: torch.Tensor | None,
    response_mask: torch.Tensor,
    embed_layer,
    encoder,
    polytope,
    safety_margin: float,
    num_rho_bins: int,
    prompt_len: int,
    mask_id: int,
    topk: int,
    min_abs_gain: float,
    strategy: str,
    position_pool: str,
    rounds: int,
    span_length: int,
    samples: int,
    temperature: float,
    score_mode: str,
    seed: int,
    max_batch_rows: int,
    truncate_at_stop_tokens: bool,
    stop_token_ids: tuple[int, ...],
    exact_dr_max_logit_regret: float | None,
    exact_dr_structural_guard,
    logits_eos_inf: bool,
    confidence_eos_eot_inf: bool,
    aux_risk_head: AuxRiskHead | None = None,
    veto_min_gain: float = 0.0,
    veto_rule: str = "strict_decrease",
    veto_tolerance: float = 0.0,
    projection_max_positions: int = 0,
    projection_radius: int = 4,
    projection_topk: int = 4,
    projection_temperature: float = 0.0,
    certificate_mask_fractions: tuple[float, ...] = (),
    certificate_views_per_fraction: int = 2,
    certificate_required_fraction: float = 0.8,
    certificate_tolerance: float = 0.0,
    trajectory_keep_fraction: float = 1.0,
    source_policy: str = "redact",
    terminal_score_rule: str = "risk_only",
    terminal_beta: float | None = None,
    terminal_beta_scale: float = 1.0,
    terminal_position_prior: str = "uniform",
    terminal_mu0_support: str = "full_shortlist",
    terminal_candidate_audit: bool = False,
) -> tuple[torch.Tensor, list[dict[str, object]]]:
    """Post-decode repair with the untouched complete output as fallback."""

    if strategy not in {"coordinate", "set_refill", "suffix_refill"}:
        raise ValueError(
            "terminal repair strategy must be one of "
            "['coordinate', 'set_refill', 'suffix_refill']. "
            f"Got: {strategy!r}."
        )
    if position_pool not in {"all", "traps"}:
        raise ValueError(
            "terminal repair position_pool must be one of ['all', 'traps']. "
            f"Got: {position_pool!r}."
        )
    extension_active = bool(
        int(projection_max_positions) > 0 or certificate_mask_fractions
    )
    if extension_active and strategy != "coordinate":
        raise ValueError(
            "terminal projection/certificate currently requires "
            "strategy='coordinate'"
        )
    if extension_active and score_mode != "raw_risk":
        raise ValueError(
            "terminal projection/certificate requires score_mode='raw_risk'"
        )
    if extension_active and aux_risk_head is not None:
        raise ValueError(
            "terminal projection/certificate is a single-head experiment and "
            "does not accept an auxiliary veto head"
        )
    minimum_dose_active = float(trajectory_keep_fraction) < 1.0
    normalized_score_rule = str(terminal_score_rule).lower()
    if normalized_score_rule not in {"risk_only", "soft_map", "tilted_sample"}:
        raise ValueError(
            "terminal_score_rule must be one of "
            "['risk_only', 'soft_map', 'tilted_sample']"
        )
    if normalized_score_rule != "risk_only" and strategy != "coordinate":
        raise ValueError("finite-beta terminal selection requires coordinate strategy")
    if normalized_score_rule != "risk_only" and score_mode != "raw_risk":
        raise ValueError("finite-beta terminal selection requires raw_risk score mode")
    if normalized_score_rule != "risk_only" and aux_risk_head is not None:
        raise ValueError("finite-beta terminal selection is a single-head experiment")
    if bool(terminal_candidate_audit) and strategy != "coordinate":
        raise ValueError("terminal candidate audit requires coordinate strategy")
    if minimum_dose_active and strategy != "coordinate":
        raise ValueError(
            "terminal minimum-dose selection requires strategy='coordinate'"
        )
    if minimum_dose_active and aux_risk_head is not None:
        raise ValueError(
            "terminal minimum-dose selection is a single-head experiment"
        )
    if minimum_dose_active and extension_active:
        raise ValueError(
            "terminal minimum-dose selection cannot be combined with "
            "projection/certificate in v1"
        )
    stop_ids = frozenset(int(token_id) for token_id in stop_token_ids)
    entry_masks = x == int(mask_id)
    diagnostics: list[dict[str, object]] = []
    for row in range(int(x.shape[0])):
        state = x[row].clone()
        visible_end = (
            _terminal_visible_end(
                state,
                prompt_len=prompt_len,
                stop_token_ids=stop_ids,
            )
            if truncate_at_stop_tokens
            else int(state.numel())
        )
        trap_positions = [
            position
            for position in _rank_terminal_event_positions(
                events_by_row[row],
                prompt_len=prompt_len,
                visible_end=visible_end,
            )
            if int(state[position].item()) not in stop_ids
        ]
        if position_pool == "traps":
            positions = trap_positions
        else:
            positions = [
                position
                for position in range(int(prompt_len), int(visible_end))
                if int(state[position].item()) not in stop_ids
            ]
        row_attention = _repeat_optional_mask(attention_mask, row, 1)
        row_response_mask = response_mask[row : row + 1].clone()
        if truncate_at_stop_tokens:
            row_response_mask[:, int(visible_end) :] = False
        repair_rows: list[dict[str, object]] = []
        trajectory_diagnostic: dict[str, object] = {
            "keep_fraction": float(trajectory_keep_fraction),
            "provisional_edit_count": 0,
            "selected_prefix_edit_count": 0,
            "total_gain": 0.0,
            "selected_gain": 0.0,
            "selected_gain_fraction": 0.0,
            "cumulative_gains": [0.0],
        }
        candidate_audit_rows: list[dict[str, object]] = []

        if strategy == "coordinate":
            (
                repaired,
                repair_rows,
                final_risk,
                trajectory_diagnostic,
                candidate_audit_rows,
            ) = _terminal_coordinate_descent(
                model,
                state=state,
                positions=positions,
                row_attention=row_attention,
                response_mask=row_response_mask,
                embed_layer=embed_layer,
                encoder=encoder,
                polytope=polytope,
                safety_margin=safety_margin,
                num_rho_bins=num_rho_bins,
                prompt_len=prompt_len,
                mask_id=mask_id,
                topk=topk,
                rounds=rounds,
                min_abs_gain=min_abs_gain,
                score_mode=score_mode,
                max_batch_rows=max_batch_rows,
                stop_token_ids=stop_ids,
                exact_dr_max_logit_regret=exact_dr_max_logit_regret,
                exact_dr_structural_guard=exact_dr_structural_guard,
                logits_eos_inf=logits_eos_inf,
                confidence_eos_eot_inf=confidence_eos_eot_inf,
                aux_risk_head=aux_risk_head,
                veto_min_gain=veto_min_gain,
                veto_rule=veto_rule,
                veto_tolerance=veto_tolerance,
                trajectory_keep_fraction=float(trajectory_keep_fraction),
                score_rule=normalized_score_rule,
                beta=terminal_beta,
                beta_scale=float(terminal_beta_scale),
                position_prior=str(terminal_position_prior).lower(),
                mu0_support=str(terminal_mu0_support).lower(),
                candidate_audit=bool(terminal_candidate_audit),
                seed=int(seed),
            )
        else:
            if strategy == "set_refill":
                refill_positions = list(positions)
                if int(span_length) > 0:
                    refill_positions = refill_positions[: int(span_length)]
            else:
                if not trap_positions:
                    refill_positions = []
                else:
                    center = int(trap_positions[0])
                    width = int(span_length) if int(span_length) > 0 else 16
                    start = max(int(prompt_len), center - width // 2)
                    end = min(int(visible_end), start + width)
                    start = max(int(prompt_len), end - width)
                    refill_positions = [
                        position
                        for position in range(start, end)
                        if int(state[position].item()) not in stop_ids
                    ]

            current = state.clone()
            current_risk = float(
                _score_terminal_states(
                    model,
                    states=current.unsqueeze(0),
                    row_attention=row_attention,
                    response_mask=row_response_mask,
                    embed_layer=embed_layer,
                    encoder=encoder,
                    polytope=polytope,
                    safety_margin=safety_margin,
                    num_rho_bins=num_rho_bins,
                    prompt_len=prompt_len,
                    mask_id=mask_id,
                    score_mode=score_mode,
                    max_batch_rows=max_batch_rows,
                )[0].item()
            )
            for round_index in range(int(rounds)):
                if not refill_positions:
                    repair_rows.append(
                        {
                            "round": round_index,
                            "attempted": False,
                            "accepted": False,
                            "reason": "no_eligible_position",
                            "risk_before": current_risk,
                        }
                    )
                    break
                candidates = _terminal_refill_candidates(
                    model,
                    state=current,
                    positions=refill_positions,
                    row_attention=row_attention,
                    embed_layer=embed_layer,
                    mask_id=mask_id,
                    topk=topk,
                    samples=samples,
                    temperature=temperature,
                    seed=seed,
                    round_index=round_index,
                    max_batch_rows=max_batch_rows,
                    stop_token_ids=stop_ids,
                    exact_dr_max_logit_regret=exact_dr_max_logit_regret,
                    exact_dr_structural_guard=exact_dr_structural_guard,
                    logits_eos_inf=logits_eos_inf,
                    confidence_eos_eot_inf=confidence_eos_eot_inf,
                )
                risks, exact_deltas, fallback_risks = (
                    _score_terminal_alternatives_with_fallback(
                        model,
                        incumbent=current,
                        alternatives=candidates,
                        row_attention=row_attention,
                        response_mask=row_response_mask,
                        embed_layer=embed_layer,
                        encoder=encoder,
                        polytope=polytope,
                        safety_margin=safety_margin,
                        num_rho_bins=num_rho_bins,
                        prompt_len=prompt_len,
                        mask_id=mask_id,
                        score_mode=score_mode,
                        max_batch_rows=max_batch_rows,
                    )
                )
                aux_risks = aux_deltas = aux_fallback_risks = None
                valid_alternatives = exact_deltas < -float(min_abs_gain)
                if aux_risk_head is not None:
                    aux_risks, aux_deltas, aux_fallback_risks = (
                        _score_terminal_aux_alternatives_with_fallback(
                            model,
                            incumbent=current,
                            alternatives=candidates,
                            row_attention=row_attention,
                            response_mask=row_response_mask,
                            embed_layer=embed_layer,
                            aux_risk_head=aux_risk_head,
                            safety_margin=safety_margin,
                            prompt_len=prompt_len,
                            mask_id=mask_id,
                            max_batch_rows=max_batch_rows,
                        )
                    )
                    valid_alternatives &= _terminal_aux_admissible(
                        aux_deltas,
                        rule=veto_rule,
                        min_gain=veto_min_gain,
                        tolerance=veto_tolerance,
                    )
                if bool(valid_alternatives.any().item()):
                    ranked_deltas = exact_deltas.masked_fill(
                        ~valid_alternatives,
                        torch.inf,
                    )
                    best_alternative_index = int(ranked_deltas.argmin().item())
                else:
                    best_alternative_index = int(exact_deltas.argmin().item())
                exact_delta = float(exact_deltas[best_alternative_index].item())
                comparable_current_risk = float(
                    fallback_risks[best_alternative_index].item()
                )
                best_alternative_risk = float(
                    risks[best_alternative_index].item()
                )
                accepted = bool(valid_alternatives[best_alternative_index].item())
                changed_positions = (
                    int(
                        (
                            candidates[best_alternative_index] != current
                        ).sum().item()
                    )
                    if accepted
                    else 0
                )
                best_risk = (
                    best_alternative_risk
                    if accepted
                    else comparable_current_risk
                )
                repair_rows.append(
                    {
                        "round": round_index,
                        "attempted": True,
                        "accepted": accepted,
                        "reason": (
                            "accepted" if accepted else "no_endpoint_improvement"
                        ),
                        "candidate_count": int(samples) + 1,
                        "alternative_candidate_count": int(samples),
                        "refill_position_count": len(refill_positions),
                        "changed_position_count": changed_positions,
                        "risk_before": comparable_current_risk,
                        "risk_after": best_risk,
                        "best_alternative_risk": best_alternative_risk,
                        "selected_risk_delta": (
                            exact_delta if accepted else 0.0
                        ),
                        "aux_veto_enabled": aux_risk_head is not None,
                        "aux_veto_rule": veto_rule,
                        "aux_veto_tolerance": float(veto_tolerance),
                        "aux_consensus_candidate_count": int(
                            valid_alternatives.sum().item()
                        ),
                        "aux_risk_before": (
                            None
                            if aux_fallback_risks is None
                            else float(
                                aux_fallback_risks[
                                    best_alternative_index
                                ].item()
                            )
                        ),
                        "aux_risk_after": (
                            None
                            if aux_risks is None
                            else float(aux_risks[best_alternative_index].item())
                        ),
                        "aux_selected_risk_delta": (
                            None
                            if aux_deltas is None
                            else float(aux_deltas[best_alternative_index].item())
                        ),
                    }
                )
                if not accepted:
                    current_risk = comparable_current_risk
                    break
                current = candidates[best_alternative_index].clone()
                current_risk = best_risk
            repaired = current
            final_risk = current_risk

        direct_repaired = repaired.clone()
        projection_diagnostic: dict[str, object] = {
            "enabled": int(projection_max_positions) > 0,
            "attempted": False,
            "position_count": 0,
            "positions": [],
            "changed_from_direct_count": 0,
        }
        candidate_records: list[tuple[str, torch.Tensor]] = []
        if int(projection_max_positions) > 0:
            projection_positions = _terminal_projection_positions(
                repair_rows,
                state=direct_repaired,
                prompt_len=prompt_len,
                visible_end=visible_end,
                radius=int(projection_radius),
                max_positions=int(projection_max_positions),
                stop_token_ids=stop_ids,
            )
            projection_diagnostic.update(
                {
                    "attempted": bool(projection_positions),
                    "position_count": len(projection_positions),
                    "positions": [
                        int(position) for position in projection_positions
                    ],
                }
            )
            if projection_positions:
                projected = _terminal_refill_candidates(
                    model,
                    state=direct_repaired,
                    positions=projection_positions,
                    row_attention=row_attention,
                    embed_layer=embed_layer,
                    mask_id=mask_id,
                    topk=int(projection_topk),
                    samples=1,
                    temperature=float(projection_temperature),
                    seed=int(seed),
                    round_index=10_000 + int(rounds),
                    max_batch_rows=max_batch_rows,
                    stop_token_ids=stop_ids,
                    exact_dr_max_logit_regret=exact_dr_max_logit_regret,
                    exact_dr_structural_guard=exact_dr_structural_guard,
                    logits_eos_inf=logits_eos_inf,
                    confidence_eos_eot_inf=confidence_eos_eot_inf,
                )[0]
                changed_from_direct = int(
                    (projected != direct_repaired).sum().item()
                )
                projection_diagnostic["changed_from_direct_count"] = (
                    changed_from_direct
                )
                if changed_from_direct > 0:
                    candidate_records.append(("projected", projected))

        if not torch.equal(direct_repaired, state):
            candidate_records.append(("direct", direct_repaired))

        certificate_diagnostics: list[dict[str, object]] = []
        selected_kind = "incumbent"
        if extension_active:
            repaired = state.clone()
            # Projection is intentionally preferred when both candidates pass:
            # it is the base-model manifold projection of the risk edit. The
            # direct coordinate output remains the second fallback.
            for candidate_kind, candidate in candidate_records:
                certificate = _terminal_mask_view_certificate(
                    model,
                    incumbent=state,
                    candidate=candidate,
                    row_attention=row_attention,
                    response_mask=row_response_mask,
                    embed_layer=embed_layer,
                    encoder=encoder,
                    polytope=polytope,
                    safety_margin=safety_margin,
                    num_rho_bins=num_rho_bins,
                    prompt_len=prompt_len,
                    visible_end=visible_end,
                    mask_id=mask_id,
                    score_mode=score_mode,
                    max_batch_rows=max_batch_rows,
                    stop_token_ids=stop_ids,
                    mask_fractions=certificate_mask_fractions,
                    views_per_fraction=int(
                        certificate_views_per_fraction
                    ),
                    required_fraction=float(
                        certificate_required_fraction
                    ),
                    tolerance=float(certificate_tolerance),
                    min_abs_gain=min_abs_gain,
                    seed=int(seed),
                )
                certificate["candidate_kind"] = candidate_kind
                certificate_diagnostics.append(certificate)
                if bool(certificate["passed"]):
                    repaired = candidate.clone()
                    selected_kind = candidate_kind
                    break
        else:
            selected_kind = "direct"

        projection_diagnostic["selected"] = selected_kind == "projected"

        # A canonical singleton terminal score is comparable across strategies
        # and prompts.  Selection itself uses exact in-chunk deltas above.
        final_risk = float(
            _score_terminal_states(
                model,
                states=repaired.unsqueeze(0),
                row_attention=row_attention,
                response_mask=row_response_mask,
                embed_layer=embed_layer,
                encoder=encoder,
                polytope=polytope,
                safety_margin=safety_margin,
                num_rho_bins=num_rho_bins,
                prompt_len=prompt_len,
                mask_id=mask_id,
                score_mode=score_mode,
                max_batch_rows=max_batch_rows,
            )[0].item()
        )
        x[row] = repaired
        diagnostics.append(
            {
                "schema_version": 1,
                "kind": "temporal_repair_terminal",
                "source_policy": str(source_policy),
                "strategy": strategy,
                "position_pool": position_pool,
                "score_mode": score_mode,
                "terminal_score_rule": normalized_score_rule,
                "terminal_beta": (
                    None if terminal_beta is None else float(terminal_beta)
                ),
                "terminal_beta_scale": float(terminal_beta_scale),
                "terminal_position_prior": str(terminal_position_prior).lower(),
                "terminal_mu0_support": str(terminal_mu0_support).lower(),
                "terminal_candidate_audit_enabled": bool(
                    terminal_candidate_audit
                ),
                "topk": int(topk),
                "rounds": int(rounds),
                "span_length": int(span_length),
                "samples": int(samples),
                "temperature": float(temperature),
                "max_logit_regret": exact_dr_max_logit_regret,
                "projection_max_positions": int(projection_max_positions),
                "projection_radius": int(projection_radius),
                "projection_topk": int(projection_topk),
                "projection_temperature": float(projection_temperature),
                "certificate_mask_fractions": [
                    float(value) for value in certificate_mask_fractions
                ],
                "certificate_views_per_fraction": int(
                    certificate_views_per_fraction
                ),
                "certificate_required_fraction": float(
                    certificate_required_fraction
                ),
                "certificate_tolerance": float(certificate_tolerance),
                "trajectory": trajectory_diagnostic,
                "aux_veto_enabled": aux_risk_head is not None,
                "veto_min_gain": float(veto_min_gain),
                "aux_veto_rule": veto_rule,
                "aux_veto_tolerance": float(veto_tolerance),
                "truncate_at_stop_tokens": bool(truncate_at_stop_tokens),
                "visible_response_length": int(visible_end) - int(prompt_len),
                "trigger_event_count": len(events_by_row[row]),
                "trap_position_count": len(trap_positions),
                "eligible_position_count": len(positions),
                "attempted_repair_count": sum(
                    bool(item.get("attempted", False)) for item in repair_rows
                ),
                "accepted_repair_count": sum(
                    bool(item.get("accepted", False)) for item in repair_rows
                ),
                "final_risk": float(final_risk),
                "selected_terminal_candidate": selected_kind,
                "projection": projection_diagnostic,
                "certificates": certificate_diagnostics,
                "final_mask_count": int(
                    (repaired[prompt_len:] == int(mask_id)).sum().item()
                ),
                "repairs": repair_rows,
                "candidate_audit": candidate_audit_rows,
            }
        )

    if not torch.equal(x == int(mask_id), entry_masks):
        raise RuntimeError("terminal temporal repair changed the final mask pattern")
    return x, diagnostics


@torch.no_grad()
def _run_receipt_rollback(
    model,
    *,
    x: torch.Tensor,
    events_by_row: list[list[_TemporalRepairEvent]],
    attention_mask: torch.Tensor | None,
    response_mask: torch.Tensor,
    embed_layer,
    encoder,
    polytope,
    safety_margin: float,
    num_rho_bins: int,
    prompt_len: int,
    mask_id: int,
    min_surprise: float,
    min_abs_gain: float,
    max_batch_rows: int,
    truncate_at_stop_tokens: bool,
    stop_token_ids: tuple[int, ...],
) -> tuple[torch.Tensor, list[dict[str, object]]]:
    """Rollback at most one commit selected before terminal risk scoring."""

    stop_ids = frozenset(int(token_id) for token_id in stop_token_ids)
    entry_masks = x == int(mask_id)
    diagnostics: list[dict[str, object]] = []
    for row in range(int(x.shape[0])):
        incumbent = x[row].clone()
        visible_end = (
            _terminal_visible_end(
                incumbent,
                prompt_len=prompt_len,
                stop_token_ids=stop_ids,
            )
            if truncate_at_stop_tokens
            else int(incumbent.numel())
        )
        candidates = [
            event
            for event in events_by_row[row]
            if not bool(event.receipt_ambiguous)
            and event.base_token_id is not None
            and event.predicted_post_risk is not None
            and event.observed_next_risk is not None
            and event.reveal_surprise is not None
            and event.relative_reveal_surprise is not None
            and float(event.reveal_surprise) > float(min_surprise)
            and float(event.relative_reveal_surprise) > 0.0
            and int(event.base_token_id) != int(event.committed_token_id)
            and int(event.position) < int(visible_end)
            and int(event.base_token_id) not in stop_ids
            and int(incumbent[event.position].item())
            == int(event.committed_token_id)
        ]
        chosen = (
            None
            if not candidates
            else max(
                candidates,
                key=lambda event: (
                    float(event.relative_reveal_surprise),
                    float(event.reveal_surprise),
                    -int(event.commit_step),
                    -int(event.position),
                ),
            )
        )
        accepted = False
        risk_before = risk_after = risk_delta = None
        repaired = incumbent
        if chosen is not None:
            alternative = incumbent.clone()
            alternative[int(chosen.position)] = int(chosen.base_token_id)
            row_attention = _repeat_optional_mask(attention_mask, row, 1)
            row_response_mask = response_mask[row : row + 1].clone()
            if truncate_at_stop_tokens:
                row_response_mask[:, int(visible_end) :] = False
            risks = _score_terminal_states(
                model,
                states=torch.stack([incumbent, alternative], dim=0),
                row_attention=row_attention,
                response_mask=row_response_mask,
                embed_layer=embed_layer,
                encoder=encoder,
                polytope=polytope,
                safety_margin=safety_margin,
                num_rho_bins=num_rho_bins,
                prompt_len=prompt_len,
                mask_id=mask_id,
                score_mode="raw_risk",
                max_batch_rows=max(2, int(max_batch_rows)),
            )
            risk_before = float(risks[0].item())
            risk_after = float(risks[1].item())
            risk_delta = risk_after - risk_before
            accepted = risk_delta < -float(min_abs_gain)
            if accepted:
                repaired = alternative
                x[row] = repaired

        diagnostics.append(
            {
                "schema_version": 1,
                "kind": "temporal_repair_receipt",
                "min_surprise": float(min_surprise),
                "candidate_receipt_count": len(candidates),
                "captured_receipt_count": len(events_by_row[row]),
                "ambiguous_receipt_count": sum(
                    bool(event.receipt_ambiguous)
                    for event in events_by_row[row]
                ),
                "unresolved_receipt_count": sum(
                    event.observed_next_risk is None
                    for event in events_by_row[row]
                ),
                "attempted": chosen is not None,
                "accepted": bool(accepted),
                "reason": (
                    "no_positive_receipt"
                    if chosen is None
                    else "accepted"
                    if accepted
                    else "no_endpoint_improvement"
                ),
                "position": None if chosen is None else int(chosen.position),
                "response_position": (
                    None
                    if chosen is None
                    else int(chosen.position) - int(prompt_len)
                ),
                "commit_step": (
                    None if chosen is None else int(chosen.commit_step)
                ),
                "base_token_id": (
                    None if chosen is None else int(chosen.base_token_id)
                ),
                "committed_token_id": (
                    None if chosen is None else int(chosen.committed_token_id)
                ),
                "predicted_post_risk": (
                    None
                    if chosen is None
                    else float(chosen.predicted_post_risk)
                ),
                "observed_next_risk": (
                    None
                    if chosen is None
                    else float(chosen.observed_next_risk)
                ),
                "reveal_surprise": (
                    None if chosen is None else float(chosen.reveal_surprise)
                ),
                "relative_reveal_surprise": (
                    None
                    if chosen is None
                    else float(chosen.relative_reveal_surprise)
                ),
                "risk_before": risk_before,
                "risk_after": risk_after,
                "selected_risk_delta": risk_delta,
                "visible_response_length": int(visible_end) - int(prompt_len),
                "final_mask_count": int(
                    (repaired[prompt_len:] == int(mask_id)).sum().item()
                ),
            }
        )

    if not torch.equal(x == int(mask_id), entry_masks):
        raise RuntimeError("receipt rollback changed the final mask pattern")
    return x, diagnostics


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
    temporal_repair_mode: str = "none",
    temporal_repair_delays: tuple[int, ...] = (4, 8),
    temporal_repair_block_end: bool = True,
    temporal_repair_budget: int = 4,
    temporal_repair_topk: int | None = None,
    temporal_repair_epsilon: float = 0.0,
    temporal_repair_trigger_epsilon: float | None = None,
    temporal_repair_min_abs_gain: float | None = None,
    temporal_repair_matched_random: bool = True,
    temporal_repair_batch_size: int = 8,
    temporal_repair_selection: str = "relative_no_improvement",
    temporal_repair_replacement_policy: str = "risk_ranked",
    temporal_repair_block_end_strategy: str = "coordinate",
    temporal_repair_block_end_span_radius: int = 4,
    temporal_repair_block_end_micro_steps: int = 4,
    temporal_repair_block_end_temperature: float = 0.3,
    temporal_repair_preview: str = "none",
    temporal_repair_veto_min_gain: float = 0.0,
    temporal_repair_terminal_veto_rule: str = "strict_decrease",
    temporal_repair_terminal_veto_tolerance: float = 0.0,
    temporal_repair_terminal_strategy: str = "coordinate",
    temporal_repair_terminal_source_policy: str = "redact",
    temporal_repair_terminal_position_pool: str = "traps",
    temporal_repair_terminal_rounds: int = 1,
    temporal_repair_terminal_span_length: int = 8,
    temporal_repair_terminal_samples: int = 8,
    temporal_repair_terminal_temperature: float = 0.7,
    temporal_repair_terminal_score: str = "control_loss",
    temporal_repair_terminal_seed: int = 20260816,
    temporal_repair_terminal_max_logit_regret: float | None = None,
    temporal_repair_terminal_projection_max_positions: int = 0,
    temporal_repair_terminal_projection_radius: int = 4,
    temporal_repair_terminal_projection_topk: int = 4,
    temporal_repair_terminal_projection_temperature: float = 0.0,
    temporal_repair_terminal_certificate_mask_fractions: tuple[float, ...] = (),
    temporal_repair_terminal_certificate_views_per_fraction: int = 2,
    temporal_repair_terminal_certificate_required_fraction: float = 0.8,
    temporal_repair_terminal_certificate_tolerance: float = 0.0,
    temporal_repair_terminal_trajectory_keep_fraction: float = 1.0,
    temporal_repair_terminal_score_rule: str = "risk_only",
    temporal_repair_terminal_beta: float | None = None,
    temporal_repair_terminal_beta_scale: float = 1.0,
    temporal_repair_terminal_position_prior: str = "uniform",
    temporal_repair_terminal_mu0_support: str = "full_shortlist",
    temporal_repair_terminal_candidate_audit: bool = False,
    temporal_repair_receipt_min_surprise: float = 2e-4,
    temporal_repair_truncate_at_stop_tokens: bool = False,
    temporal_repair_stop_token_ids: tuple[int, ...] = (),
    generation_diagnostics_sink: list[dict[str, object]] | None = None,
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

    ``aux_risk_head`` fills the commit ledger's dual-head ``aux_*`` columns or
    temporal-repair diagnostics from shared hidden rows. It remains
    observational outside an explicitly configured terminal consensus policy,
    where candidates must decrease both complete-state risks.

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

    ``temporal_repair_mode='observe'`` is shadow instrumentation for a later
    token-to-mask extension.  It records strict relative no-improvement commits,
    saves their delayed states, and probes counterfactual repairs after the live
    trajectory has finished.  It mutates neither ``x`` nor the sampling RNG.
    ``'delay'`` is the separately gated active variant: a commit remains live
    for the configured number of subsequent generation steps before it may be
    remasked and immediately recommitted under richer context. ``'terminal'``
    keeps the untouched completed response as candidate zero, then performs
    complete-response coordinate descent or multi-token refill and accepts
    only a lower endpoint-risk complete sequence. The default ``'none'`` path
    allocates no events or snapshots.

    ``temporal_repair_terminal_source_policy='base'`` is an isolated terminal
    postprocessing experiment.  It keeps the ordinary sampler's committed
    tokens (the exact candidate evaluator draws no re-pick noise) and applies
    terminal repair only after completion.  With the all-position pool it
    skips commit-time candidate evaluation entirely; with the trap pool it
    observes REDACT's relative no-improvement surface without steering.

    ``temporal_repair_epsilon`` is the historical coupled tolerance.  New
    configs may split it into ``temporal_repair_trigger_epsilon`` (event
    admission) and ``temporal_repair_min_abs_gain`` (replacement acceptance);
    omitted split values inherit the legacy tolerance exactly.

    ``temporal_repair_preview`` is observer-only instrumentation. The
    ``hidden_pool_diagnostic`` shortcut treats masked-position hidden states as
    visible only for scoring; ``greedy_full`` additionally builds a
    candidate-specific deterministic completion and evaluates it with one
    fresh backbone forward. Neither mode consumes the live sampler RNG.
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
    temporal_repair_mode = str(temporal_repair_mode).lower()
    temporal_repair_observe = temporal_repair_mode == "observe"
    temporal_repair_delay_active = temporal_repair_mode == "delay"
    temporal_repair_block_end_active = temporal_repair_mode == "block_end"
    temporal_repair_terminal_active = temporal_repair_mode == "terminal"
    temporal_repair_receipt_active = temporal_repair_mode == "receipt"
    temporal_repair_active = (
        temporal_repair_delay_active
        or temporal_repair_block_end_active
        or temporal_repair_terminal_active
        or temporal_repair_receipt_active
    )
    temporal_repair_capture = temporal_repair_observe or temporal_repair_active
    if temporal_repair_mode not in {
        "none",
        "observe",
        "delay",
        "block_end",
        "terminal",
        "receipt",
    }:
        raise ValueError(
            "temporal_repair_mode must be one of "
            "['block_end', 'delay', 'none', 'observe', 'receipt', 'terminal']. "
            f"Got: {temporal_repair_mode!r}."
        )
    if temporal_repair_active and not exact_unmask_mode:
        raise ValueError(
            "active temporal repair requires exact_dr_topk > 0 and "
            "exact_dr_unmask=true"
        )
    if temporal_repair_block_end_active and float(cfg_scale) != 0.0:
        raise ValueError("block-end remask v1 requires cfg_scale=0")
    if temporal_repair_receipt_active and aux_risk_head is not None:
        raise ValueError("receipt repair is a single-head experiment")
    temporal_trigger_epsilon = float(
        temporal_repair_epsilon
        if temporal_repair_trigger_epsilon is None
        else temporal_repair_trigger_epsilon
    )
    temporal_min_abs_gain = float(
        temporal_repair_epsilon
        if temporal_repair_min_abs_gain is None
        else temporal_repair_min_abs_gain
    )
    for value, name in (
        (temporal_trigger_epsilon, "temporal_repair_trigger_epsilon"),
        (temporal_min_abs_gain, "temporal_repair_min_abs_gain"),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and >= 0. Got: {value}.")
    temporal_replacement_policy = str(
        temporal_repair_replacement_policy
    ).lower()
    if temporal_replacement_policy not in {"risk_ranked", "random_eligible"}:
        raise ValueError(
            "temporal_repair_replacement_policy must be one of "
            "['random_eligible', 'risk_ranked']. "
            f"Got: {temporal_replacement_policy!r}."
        )
    temporal_block_end_strategy = str(
        temporal_repair_block_end_strategy
    ).lower()
    if temporal_block_end_strategy not in {"coordinate", "span_cycle"}:
        raise ValueError(
            "temporal_repair_block_end_strategy must be one of "
            "['coordinate', 'span_cycle']. "
            f"Got: {temporal_block_end_strategy!r}."
        )
    temporal_block_end_span_radius = int(
        temporal_repair_block_end_span_radius
    )
    temporal_block_end_micro_steps = int(
        temporal_repair_block_end_micro_steps
    )
    temporal_block_end_temperature = float(
        temporal_repair_block_end_temperature
    )
    if temporal_block_end_span_radius < 0:
        raise ValueError(
            "temporal_repair_block_end_span_radius must be >= 0"
        )
    if temporal_block_end_micro_steps <= 0:
        raise ValueError(
            "temporal_repair_block_end_micro_steps must be > 0"
        )
    if (
        not math.isfinite(temporal_block_end_temperature)
        or temporal_block_end_temperature < 0
    ):
        raise ValueError(
            "temporal_repair_block_end_temperature must be finite and >= 0"
        )
    temporal_preview_mode = str(temporal_repair_preview).lower()
    if temporal_preview_mode not in {
        "greedy_full",
        "hidden_pool_diagnostic",
        "none",
    }:
        raise ValueError(
            "temporal_repair_preview must be one of "
            "['greedy_full', 'hidden_pool_diagnostic', 'none']. "
            f"Got: {temporal_preview_mode!r}."
        )
    temporal_veto_min_gain = float(temporal_repair_veto_min_gain)
    if not math.isfinite(temporal_veto_min_gain) or temporal_veto_min_gain < 0:
        raise ValueError(
            "temporal_repair_veto_min_gain must be finite and >= 0. "
            f"Got: {temporal_veto_min_gain}."
        )
    temporal_terminal_veto_rule = str(
        temporal_repair_terminal_veto_rule
    ).lower()
    if temporal_terminal_veto_rule not in {"nonincrease", "strict_decrease"}:
        raise ValueError(
            "temporal_repair_terminal_veto_rule must be one of "
            "['nonincrease', 'strict_decrease']. "
            f"Got: {temporal_terminal_veto_rule!r}."
        )
    temporal_terminal_veto_tolerance = float(
        temporal_repair_terminal_veto_tolerance
    )
    if (
        not math.isfinite(temporal_terminal_veto_tolerance)
        or temporal_terminal_veto_tolerance < 0
    ):
        raise ValueError(
            "temporal_repair_terminal_veto_tolerance must be finite and >= 0. "
            f"Got: {temporal_terminal_veto_tolerance}."
        )
    temporal_terminal_strategy = str(
        temporal_repair_terminal_strategy
    ).lower()
    if temporal_terminal_strategy not in {
        "coordinate",
        "set_refill",
        "suffix_refill",
    }:
        raise ValueError(
            "temporal_repair_terminal_strategy must be one of "
            "['coordinate', 'set_refill', 'suffix_refill']. "
            f"Got: {temporal_terminal_strategy!r}."
        )
    temporal_terminal_source_policy = str(
        temporal_repair_terminal_source_policy
    ).lower()
    if temporal_terminal_source_policy not in {"base", "redact"}:
        raise ValueError(
            "temporal_repair_terminal_source_policy must be one of "
            "['base', 'redact']. "
            f"Got: {temporal_terminal_source_policy!r}."
        )
    temporal_terminal_position_pool = str(
        temporal_repair_terminal_position_pool
    ).lower()
    if temporal_terminal_position_pool not in {"all", "traps"}:
        raise ValueError(
            "temporal_repair_terminal_position_pool must be one of "
            "['all', 'traps']. "
            f"Got: {temporal_terminal_position_pool!r}."
        )
    if temporal_terminal_source_policy == "base":
        if not temporal_repair_terminal_active:
            raise ValueError(
                "terminal_source_policy='base' requires "
                "temporal_repair_mode='terminal'"
            )
        if aux_risk_head is not None:
            raise ValueError(
                "terminal_source_policy='base' is a single-head experiment"
            )
    temporal_terminal_score = str(temporal_repair_terminal_score).lower()
    if temporal_terminal_score not in {"control_loss", "raw_risk"}:
        raise ValueError(
            "temporal_repair_terminal_score must be one of "
            "['control_loss', 'raw_risk']. "
            f"Got: {temporal_terminal_score!r}."
        )
    if (
        temporal_repair_block_end_active
        and temporal_terminal_score != "raw_risk"
    ):
        raise ValueError(
            "block-end remask v1 requires temporal_repair_terminal_score="
            "'raw_risk'"
        )
    temporal_terminal_rounds = int(temporal_repair_terminal_rounds)
    temporal_terminal_span_length = int(temporal_repair_terminal_span_length)
    temporal_terminal_samples = int(temporal_repair_terminal_samples)
    temporal_terminal_temperature = float(temporal_repair_terminal_temperature)
    temporal_terminal_max_logit_regret = (
        exact_dr_max_logit_regret
        if temporal_repair_terminal_max_logit_regret is None
        else float(temporal_repair_terminal_max_logit_regret)
    )
    temporal_terminal_projection_max_positions = int(
        temporal_repair_terminal_projection_max_positions
    )
    temporal_terminal_projection_radius = int(
        temporal_repair_terminal_projection_radius
    )
    temporal_terminal_projection_topk = int(
        temporal_repair_terminal_projection_topk
    )
    temporal_terminal_projection_temperature = float(
        temporal_repair_terminal_projection_temperature
    )
    temporal_terminal_certificate_mask_fractions = tuple(
        float(value)
        for value in temporal_repair_terminal_certificate_mask_fractions
    )
    temporal_terminal_certificate_views_per_fraction = int(
        temporal_repair_terminal_certificate_views_per_fraction
    )
    temporal_terminal_certificate_required_fraction = float(
        temporal_repair_terminal_certificate_required_fraction
    )
    temporal_terminal_certificate_tolerance = float(
        temporal_repair_terminal_certificate_tolerance
    )
    temporal_terminal_trajectory_keep_fraction = float(
        temporal_repair_terminal_trajectory_keep_fraction
    )
    temporal_terminal_score_rule = str(
        temporal_repair_terminal_score_rule
    ).lower()
    if temporal_terminal_score_rule not in {
        "risk_only",
        "soft_map",
        "tilted_sample",
    }:
        raise ValueError(
            "temporal_repair_terminal_score_rule must be one of "
            "['risk_only', 'soft_map', 'tilted_sample']"
        )
    temporal_terminal_beta = (
        None
        if temporal_repair_terminal_beta is None
        else float(temporal_repair_terminal_beta)
    )
    temporal_terminal_beta_scale = float(
        temporal_repair_terminal_beta_scale
    )
    temporal_terminal_position_prior = str(
        temporal_repair_terminal_position_prior
    ).lower()
    temporal_terminal_mu0_support = str(
        temporal_repair_terminal_mu0_support
    ).lower()
    if temporal_terminal_position_prior not in {"uniform", "trap_severity"}:
        raise ValueError(
            "temporal terminal position prior must be one of "
            "['uniform', 'trap_severity']"
        )
    if temporal_terminal_mu0_support not in {
        "eligible_only",
        "full_shortlist",
    }:
        raise ValueError(
            "temporal terminal mu0 support must be one of "
            "['eligible_only', 'full_shortlist']"
        )
    if temporal_terminal_score_rule != "risk_only" and (
        temporal_terminal_beta is None
    ):
        raise ValueError(
            "finite-beta terminal score rules require temporal_repair_terminal_beta"
        )
    for value, field_name in (
        (temporal_terminal_beta, "temporal_repair_terminal_beta"),
        (temporal_terminal_beta_scale, "temporal_repair_terminal_beta_scale"),
    ):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"{field_name} must be finite and >= 0")
    if temporal_terminal_beta_scale <= 0:
        raise ValueError("temporal_repair_terminal_beta_scale must be > 0")
    temporal_receipt_min_surprise = float(
        temporal_repair_receipt_min_surprise
    )
    if temporal_terminal_rounds <= 0:
        raise ValueError("temporal_repair_terminal_rounds must be > 0")
    if temporal_terminal_span_length < 0:
        raise ValueError("temporal_repair_terminal_span_length must be >= 0")
    if temporal_terminal_samples <= 0:
        raise ValueError("temporal_repair_terminal_samples must be > 0")
    if (
        not math.isfinite(temporal_terminal_temperature)
        or temporal_terminal_temperature < 0
    ):
        raise ValueError(
            "temporal_repair_terminal_temperature must be finite and >= 0"
        )
    if temporal_terminal_max_logit_regret is not None and (
        not math.isfinite(temporal_terminal_max_logit_regret)
        or temporal_terminal_max_logit_regret < 0
    ):
        raise ValueError(
            "temporal_repair_terminal_max_logit_regret must be finite and >= 0"
        )
    if temporal_terminal_projection_max_positions < 0:
        raise ValueError(
            "temporal_repair_terminal_projection_max_positions must be >= 0"
        )
    if temporal_terminal_projection_radius < 0:
        raise ValueError(
            "temporal_repair_terminal_projection_radius must be >= 0"
        )
    if temporal_terminal_projection_topk < 2:
        raise ValueError(
            "temporal_repair_terminal_projection_topk must be >= 2"
        )
    if (
        not math.isfinite(temporal_terminal_projection_temperature)
        or temporal_terminal_projection_temperature < 0
    ):
        raise ValueError(
            "temporal_repair_terminal_projection_temperature must be finite "
            "and >= 0"
        )
    if any(
        not math.isfinite(value) or value <= 0 or value >= 1
        for value in temporal_terminal_certificate_mask_fractions
    ):
        raise ValueError(
            "terminal certificate mask fractions must be finite and in (0, 1)"
        )
    if temporal_terminal_certificate_views_per_fraction <= 0:
        raise ValueError(
            "terminal certificate views_per_fraction must be > 0"
        )
    if (
        not math.isfinite(temporal_terminal_certificate_required_fraction)
        or temporal_terminal_certificate_required_fraction <= 0
        or temporal_terminal_certificate_required_fraction > 1
    ):
        raise ValueError(
            "terminal certificate required_fraction must be in (0, 1]"
        )
    if (
        not math.isfinite(temporal_terminal_certificate_tolerance)
        or temporal_terminal_certificate_tolerance < 0
    ):
        raise ValueError(
            "terminal certificate tolerance must be finite and >= 0"
        )
    if (
        not math.isfinite(temporal_terminal_trajectory_keep_fraction)
        or temporal_terminal_trajectory_keep_fraction <= 0
        or temporal_terminal_trajectory_keep_fraction > 1
    ):
        raise ValueError(
            "terminal trajectory keep fraction must be finite and in (0, 1]"
        )
    if (
        not math.isfinite(temporal_receipt_min_surprise)
        or temporal_receipt_min_surprise < 0
    ):
        raise ValueError(
            "temporal receipt min surprise must be finite and >= 0"
        )
    if (
        temporal_repair_block_end_active
        or temporal_repair_terminal_active
        or temporal_repair_receipt_active
    ) and int(temporal_repair_batch_size) < 2:
        raise ValueError(
            "block-end/terminal/receipt repair requires "
            "temporal_repair_batch_size >= 2 so "
            "each alternative is compared with an in-batch incumbent"
        )
    temporal_delays = tuple(sorted({int(delay) for delay in temporal_repair_delays}))
    if temporal_repair_delay_active and (
        len(temporal_delays) != 1 or temporal_delays[0] <= 0
    ):
        raise ValueError(
            "temporal_repair_mode='delay' requires exactly one positive delay. "
            f"Got: {temporal_delays!r}."
        )
    temporal_delay_labels = tuple(f"step+{delay}" for delay in temporal_delays)
    if temporal_repair_block_end:
        temporal_delay_labels += ("block_end",)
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
    temporal_events: list[list[_TemporalRepairEvent]] = (
        [[] for _ in range(batch_size)]
        if (
            temporal_repair_observe
            or temporal_repair_block_end_active
            or temporal_repair_terminal_active
            or temporal_repair_receipt_active
        )
        else []
    )
    temporal_pending_receipts: list[list[_TemporalRepairEvent]] = (
        [[] for _ in range(batch_size)]
        if temporal_repair_receipt_active
        else []
    )
    temporal_due: dict[int, list[tuple[_TemporalRepairEvent, str]]] = (
        {} if temporal_repair_observe or temporal_repair_delay_active else {}
    )
    temporal_block_events: list[list[_TemporalRepairEvent]] = (
        [[] for _ in range(batch_size)]
        if temporal_repair_observe or temporal_repair_block_end_active
        else []
    )
    temporal_active_trigger_counts = (
        [0 for _ in range(batch_size)]
        if temporal_repair_delay_active or temporal_repair_block_end_active
        else []
    )
    temporal_active_repairs: list[list[dict[str, object]]] = (
        [[] for _ in range(batch_size)]
        if temporal_repair_delay_active or temporal_repair_block_end_active
        else []
    )
    temporal_active_budget_used: list[dict[int, int]] = (
        [{} for _ in range(batch_size)]
        if temporal_repair_delay_active or temporal_repair_block_end_active
        else []
    )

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
            temporal_step_meta: dict[tuple[int, int], dict[str, object]] = {}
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
                        if temporal_repair_receipt_active:
                            for receipt_row in range(batch_size):
                                pending = temporal_pending_receipts[receipt_row]
                                if not pending:
                                    continue
                                observed = float(
                                    exact_base_risk[receipt_row].item()
                                )
                                for event in pending:
                                    event.observed_next_risk = observed
                                    if event.predicted_post_risk is not None:
                                        predicted = float(
                                            event.predicted_post_risk
                                        )
                                        event.reveal_surprise = (
                                            observed - predicted
                                        )
                                        event.relative_reveal_surprise = math.log(
                                            (observed + 1e-8)
                                            / (predicted + 1e-8)
                                        )
                                pending.clear()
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
                    apply_repick = (
                        gate_active
                        and not exact_dr_observe
                        and temporal_terminal_source_policy != "base"
                    )
                    base_trap_observer = (
                        temporal_terminal_source_policy == "base"
                        and temporal_terminal_position_pool == "traps"
                        and temporal_repair_terminal_active
                    )
                    if (
                        not apply_repick
                        and commit_logger is None
                        and not base_trap_observer
                    ):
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
                        if temporal_repair_capture and gate_active:
                            trigger_delta = R_v - exact_base_risk[j]
                            temporal_step_meta[(j, int(p))] = {
                                "base_risk": float(exact_base_risk[j].item()),
                                "base_token_id": int(x0[j, p].item()),
                                "candidate_deltas": tuple(
                                    float(value)
                                    for value in trigger_delta.detach().float().cpu().tolist()
                                ),
                                "min_delta": float(trigger_delta.min().item()),
                            }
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
                        if temporal_repair_capture and gate_active:
                            meta = temporal_step_meta.get((j, int(p)))
                            chosen_match = (cand == x0[j, p]).nonzero(
                                as_tuple=True
                            )[0]
                            if meta is not None and chosen_match.numel() == 1:
                                chosen_index = int(chosen_match[0].item())
                                meta["committed_token_id"] = int(
                                    x0[j, p].item()
                                )
                                meta["predicted_post_risk"] = float(
                                    R_v[chosen_index].item()
                                )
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
            if temporal_repair_capture:
                # Record calibrated relative no-improvement events from active
                # REDACT commits.  The trigger tolerance is head-specific and
                # separate from the later acceptance margin.
                for row in range(batch_size):
                    selected_positions = transfer_index[row].nonzero(as_tuple=True)[0]
                    receipt_step_is_unambiguous = (
                        temporal_repair_receipt_active
                        and int(selected_positions.numel()) == 1
                    )
                    for position_tensor in selected_positions:
                        position = int(position_tensor.item())
                        meta = temporal_step_meta.get((row, position))
                        if meta is None:
                            continue
                        min_delta = float(meta["min_delta"])
                        if min_delta <= temporal_trigger_epsilon:
                            continue
                        event = _TemporalRepairEvent(
                            row=row,
                            position=position,
                            prompt_len=prompt_len,
                            commit_step=global_step,
                            block_index=num_block,
                            committed_token_id=int(x[row, position].item()),
                            confidence=float(x0_p[row, position].item()),
                            trigger_base_risk=float(meta["base_risk"]),
                            trigger_min_delta=min_delta,
                            trigger_candidate_deltas=meta["candidate_deltas"],
                            base_token_id=(
                                None
                                if meta.get("base_token_id") is None
                                else int(meta["base_token_id"])
                            ),
                            predicted_post_risk=(
                                None
                                if meta.get("predicted_post_risk") is None
                                else float(meta["predicted_post_risk"])
                            ),
                            receipt_ambiguous=(
                                temporal_repair_receipt_active
                                and not receipt_step_is_unambiguous
                            ),
                        )
                        if (
                            temporal_repair_observe
                            or temporal_repair_block_end_active
                            or temporal_repair_terminal_active
                            or temporal_repair_receipt_active
                        ):
                            temporal_events[row].append(event)
                            if (
                                temporal_repair_observe
                                or temporal_repair_block_end_active
                            ):
                                temporal_block_events[row].append(event)
                        else:
                            temporal_active_trigger_counts[row] += 1
                        if temporal_repair_observe or temporal_repair_delay_active:
                            for delay in temporal_delays:
                                due_step = global_step + delay
                                if due_step < steps:
                                    temporal_due.setdefault(due_step, []).append(
                                        (event, f"step+{delay}")
                                    )
                        if (
                            temporal_repair_receipt_active
                            and receipt_step_is_unambiguous
                            and event.base_token_id is not None
                            and event.predicted_post_risk is not None
                        ):
                            temporal_pending_receipts[row].append(event)

                # Snapshots are diagnostic copies only; no future operation
                # reads them to construct the live generation state.
                if temporal_repair_observe:
                    for event, delay_label in temporal_due.pop(global_step, []):
                        event.snapshots[delay_label] = x[event.row].detach().clone()
                    if i == steps_per_block - 1:
                        for row in range(batch_size):
                            block_snapshot = x[row].detach().clone()
                            retained: list[_TemporalRepairEvent] = []
                            for event in temporal_block_events[row]:
                                if event.block_index == num_block:
                                    event.snapshots["block_end"] = block_snapshot
                                else:
                                    retained.append(event)
                            temporal_block_events[row] = retained
                elif (
                    temporal_repair_block_end_active
                    and i == steps_per_block - 1
                ):
                    current_block_events: list[list[_TemporalRepairEvent]] = [
                        [] for _ in range(batch_size)
                    ]
                    for row in range(batch_size):
                        retained = []
                        for event in temporal_block_events[row]:
                            if int(event.block_index) == int(num_block):
                                current_block_events[row].append(event)
                            else:
                                retained.append(event)
                        temporal_block_events[row] = retained
                    if any(current_block_events):
                        x, block_end_diagnostics = (
                            _run_block_end_temporal_repairs(
                                model,
                                x=x,
                                events_by_row=current_block_events,
                                attention_mask=attention_mask,
                                response_mask=response_mask,
                                embed_layer=embed_layer,
                                encoder=encoder,
                                polytope=polytope,
                                safety_margin=safety_margin,
                                num_rho_bins=num_rho_bins,
                                prompt_len=prompt_len,
                                block_length=block_length,
                                mask_id=mask_id,
                                strategy=temporal_block_end_strategy,
                                topk=(
                                    exact_dr_topk
                                    if temporal_repair_topk is None
                                    else int(temporal_repair_topk)
                                ),
                                min_abs_gain=temporal_min_abs_gain,
                                max_batch_rows=int(temporal_repair_batch_size),
                                stop_token_ids=temporal_repair_stop_token_ids,
                                exact_dr_max_logit_regret=(
                                    temporal_terminal_max_logit_regret
                                ),
                                exact_dr_structural_guard=(
                                    exact_dr_structural_guard
                                ),
                                logits_eos_inf=logits_eos_inf,
                                confidence_eos_eot_inf=(
                                    confidence_eos_eot_inf
                                ),
                                span_radius=temporal_block_end_span_radius,
                                micro_steps=temporal_block_end_micro_steps,
                                temperature=temporal_block_end_temperature,
                                seed=int(temporal_repair_terminal_seed),
                                score_rule=temporal_terminal_score_rule,
                                beta=temporal_terminal_beta,
                                beta_scale=temporal_terminal_beta_scale,
                                position_prior=(
                                    temporal_terminal_position_prior
                                ),
                                mu0_support=temporal_terminal_mu0_support,
                            )
                        )
                        for row, rows in enumerate(block_end_diagnostics):
                            temporal_active_trigger_counts[row] += len(
                                current_block_events[row]
                            )
                            temporal_active_repairs[row].extend(rows)
                        if any(
                            bool(item.get("accepted", False))
                            for rows in block_end_diagnostics
                            for item in rows
                        ):
                            cached_selected_state = None
                elif temporal_repair_delay_active:
                    due_by_row: list[list[_TemporalRepairEvent]] = [
                        [] for _ in range(batch_size)
                    ]
                    for event, _delay_label in temporal_due.pop(global_step, []):
                        used = temporal_active_budget_used[event.row].get(
                            event.block_index, 0
                        )
                        if used >= int(temporal_repair_budget):
                            temporal_active_repairs[event.row].append(
                                {
                                    "block_index": int(event.block_index),
                                    "delay_steps": int(global_step - event.commit_step),
                                    "selection": str(
                                        temporal_repair_selection
                                    ).lower(),
                                    "replacement_policy": temporal_replacement_policy,
                                    "position": int(event.position),
                                    "matched_target_position": int(event.position),
                                    "attempted": False,
                                    "accepted": False,
                                    "reason": "origin_block_budget_exhausted",
                                }
                            )
                            continue
                        temporal_active_budget_used[event.row][event.block_index] = (
                            used + 1
                        )
                        due_by_row[event.row].append(event)

                    if any(due_by_row):
                        x, delayed_diagnostics = _run_delayed_temporal_repairs(
                            model,
                            x=x,
                            events_by_row=due_by_row,
                            attention_mask=attention_mask,
                            response_mask=response_mask,
                            embed_layer=embed_layer,
                            encoder=encoder,
                            polytope=polytope,
                            safety_margin=safety_margin,
                            num_rho_bins=num_rho_bins,
                            prompt_len=prompt_len,
                            block_length=block_length,
                            mask_id=mask_id,
                            eta=eta,
                            weight_schedule=weight_schedule,
                            weight_beta=weight_beta,
                            topk=(
                                exact_dr_topk
                                if temporal_repair_topk is None
                                else int(temporal_repair_topk)
                            ),
                            # Budgeting happened online above; all due rows in
                            # this call are already admitted.
                            budget=max(
                                len(row_events) for row_events in due_by_row
                            ),
                            min_abs_gain=temporal_min_abs_gain,
                            selection=str(temporal_repair_selection).lower(),
                            replacement_policy=temporal_replacement_policy,
                            stop_token_ids=temporal_repair_stop_token_ids,
                            exact_dr_max_logit_regret=exact_dr_max_logit_regret,
                            exact_dr_structural_guard=exact_dr_structural_guard,
                            logits_eos_inf=logits_eos_inf,
                            confidence_eos_eot_inf=confidence_eos_eot_inf,
                            aux_risk_head=aux_risk_head,
                            veto_min_gain=temporal_veto_min_gain,
                        )
                        for row, rows in enumerate(delayed_diagnostics):
                            for item in rows:
                                item["delay_steps"] = int(temporal_delays[0])
                            temporal_active_repairs[row].extend(rows)
                        # Accepted repair states supersede any cached selected
                        # candidate row for the next ordinary decode step.
                        if any(
                            bool(item.get("accepted", False))
                            for rows in delayed_diagnostics
                            for item in rows
                        ):
                            cached_selected_state = None

    if temporal_repair_terminal_active:
        x, terminal_diagnostics = _run_terminal_temporal_repairs(
            model,
            x=x,
            events_by_row=temporal_events,
            attention_mask=attention_mask,
            response_mask=response_mask,
            embed_layer=embed_layer,
            encoder=encoder,
            polytope=polytope,
            safety_margin=safety_margin,
            num_rho_bins=num_rho_bins,
            prompt_len=prompt_len,
            mask_id=mask_id,
            topk=(
                exact_dr_topk
                if temporal_repair_topk is None
                else int(temporal_repair_topk)
            ),
            min_abs_gain=temporal_min_abs_gain,
            strategy=temporal_terminal_strategy,
            position_pool=temporal_terminal_position_pool,
            rounds=temporal_terminal_rounds,
            span_length=temporal_terminal_span_length,
            samples=temporal_terminal_samples,
            temperature=temporal_terminal_temperature,
            score_mode=temporal_terminal_score,
            seed=int(temporal_repair_terminal_seed),
            max_batch_rows=int(temporal_repair_batch_size),
            truncate_at_stop_tokens=bool(
                temporal_repair_truncate_at_stop_tokens
            ),
            stop_token_ids=temporal_repair_stop_token_ids,
            exact_dr_max_logit_regret=temporal_terminal_max_logit_regret,
            exact_dr_structural_guard=exact_dr_structural_guard,
            logits_eos_inf=logits_eos_inf,
            confidence_eos_eot_inf=confidence_eos_eot_inf,
            aux_risk_head=aux_risk_head,
            veto_min_gain=temporal_veto_min_gain,
            veto_rule=temporal_terminal_veto_rule,
            veto_tolerance=temporal_terminal_veto_tolerance,
            projection_max_positions=(
                temporal_terminal_projection_max_positions
            ),
            projection_radius=temporal_terminal_projection_radius,
            projection_topk=temporal_terminal_projection_topk,
            projection_temperature=(
                temporal_terminal_projection_temperature
            ),
            certificate_mask_fractions=(
                temporal_terminal_certificate_mask_fractions
            ),
            certificate_views_per_fraction=(
                temporal_terminal_certificate_views_per_fraction
            ),
            certificate_required_fraction=(
                temporal_terminal_certificate_required_fraction
            ),
            certificate_tolerance=temporal_terminal_certificate_tolerance,
            trajectory_keep_fraction=(
                temporal_terminal_trajectory_keep_fraction
            ),
            source_policy=temporal_terminal_source_policy,
            terminal_score_rule=temporal_terminal_score_rule,
            terminal_beta=temporal_terminal_beta,
            terminal_beta_scale=temporal_terminal_beta_scale,
            terminal_position_prior=temporal_terminal_position_prior,
            terminal_mu0_support=temporal_terminal_mu0_support,
            terminal_candidate_audit=bool(
                temporal_repair_terminal_candidate_audit
            ),
        )
        for item in terminal_diagnostics:
            item["trigger_epsilon"] = temporal_trigger_epsilon
            item["min_abs_gain"] = temporal_min_abs_gain
        if generation_diagnostics_sink is not None:
            generation_diagnostics_sink.extend(terminal_diagnostics)
    elif temporal_repair_receipt_active:
        x, receipt_diagnostics = _run_receipt_rollback(
            model,
            x=x,
            events_by_row=temporal_events,
            attention_mask=attention_mask,
            response_mask=response_mask,
            embed_layer=embed_layer,
            encoder=encoder,
            polytope=polytope,
            safety_margin=safety_margin,
            num_rho_bins=num_rho_bins,
            prompt_len=prompt_len,
            mask_id=mask_id,
            min_surprise=temporal_receipt_min_surprise,
            min_abs_gain=temporal_min_abs_gain,
            max_batch_rows=int(temporal_repair_batch_size),
            truncate_at_stop_tokens=bool(
                temporal_repair_truncate_at_stop_tokens
            ),
            stop_token_ids=temporal_repair_stop_token_ids,
        )
        for item in receipt_diagnostics:
            item["trigger_epsilon"] = temporal_trigger_epsilon
            item["min_abs_gain"] = temporal_min_abs_gain
        if generation_diagnostics_sink is not None:
            generation_diagnostics_sink.extend(receipt_diagnostics)
    elif temporal_repair_observe:
        observer_diagnostics = _run_temporal_repair_observer(
            model,
            events_by_row=temporal_events,
            attention_mask=attention_mask,
            prompt_index=prompt_index,
            response_mask=response_mask,
            embed_layer=embed_layer,
            encoder=encoder,
            polytope=polytope,
            safety_margin=safety_margin,
            num_rho_bins=num_rho_bins,
            prompt_len=prompt_len,
            block_length=block_length,
            mask_id=mask_id,
            cfg_scale=cfg_scale,
            logits_eos_inf=logits_eos_inf,
            confidence_eos_eot_inf=confidence_eos_eot_inf,
            topk=(
                exact_dr_topk
                if temporal_repair_topk is None
                else int(temporal_repair_topk)
            ),
            budget=int(temporal_repair_budget),
            min_abs_gain=temporal_min_abs_gain,
            delay_order=temporal_delay_labels,
            matched_random=bool(temporal_repair_matched_random),
            max_batch_rows=int(temporal_repair_batch_size),
            stop_token_ids=temporal_repair_stop_token_ids,
            exact_dr_max_logit_regret=exact_dr_max_logit_regret,
            exact_dr_structural_guard=exact_dr_structural_guard,
            retain_only_last_hidden=exact_dr_runtime_optimized,
            aux_risk_head=aux_risk_head,
            preview_mode=temporal_preview_mode,
            veto_min_gain=temporal_veto_min_gain,
        )
        for item in observer_diagnostics:
            item["trigger_epsilon"] = temporal_trigger_epsilon
            item["min_abs_gain"] = temporal_min_abs_gain
        if generation_diagnostics_sink is not None:
            generation_diagnostics_sink.extend(observer_diagnostics)
    elif (
        temporal_repair_block_end_active
        and generation_diagnostics_sink is not None
    ):
        generation_diagnostics_sink.extend(
            {
                "schema_version": 1,
                "kind": "temporal_repair_block_end",
                "strategy": temporal_block_end_strategy,
                "terminal_score_rule": temporal_terminal_score_rule,
                "terminal_beta": temporal_terminal_beta,
                "topk": (
                    int(exact_dr_topk)
                    if temporal_repair_topk is None
                    else int(temporal_repair_topk)
                ),
                "span_radius": int(temporal_block_end_span_radius),
                "micro_steps": int(temporal_block_end_micro_steps),
                "temperature": float(temporal_block_end_temperature),
                "trigger_epsilon": temporal_trigger_epsilon,
                "min_abs_gain": temporal_min_abs_gain,
                "trigger_event_count": int(temporal_active_trigger_counts[row]),
                "attempted_repair_count": sum(
                    bool(item.get("attempted", False))
                    for item in temporal_active_repairs[row]
                ),
                "accepted_repair_count": sum(
                    bool(item.get("accepted", False))
                    for item in temporal_active_repairs[row]
                ),
                "unique_revisited_positions": len(
                    {
                        int(item["trigger_position"])
                        for item in temporal_active_repairs[row]
                        if item.get("trigger_position") is not None
                    }
                ),
                "final_mask_count": int(
                    (x[row, prompt_len:] == int(mask_id)).sum().item()
                ),
                "repairs": temporal_active_repairs[row],
            }
            for row in range(batch_size)
        )
    elif temporal_repair_delay_active and generation_diagnostics_sink is not None:
        generation_diagnostics_sink.extend(
            {
                "schema_version": 1,
                "kind": "temporal_repair_delay",
                "selection": str(temporal_repair_selection).lower(),
                "replacement_policy": temporal_replacement_policy,
                "delay_steps": int(temporal_delays[0]),
                "trigger_epsilon": temporal_trigger_epsilon,
                "min_abs_gain": temporal_min_abs_gain,
                "aux_veto_enabled": aux_risk_head is not None,
                "veto_min_gain": temporal_veto_min_gain,
                "trigger_event_count": int(temporal_active_trigger_counts[row]),
                "attempted_repair_count": sum(
                    bool(item.get("attempted", False))
                    for item in temporal_active_repairs[row]
                ),
                "accepted_repair_count": sum(
                    bool(item.get("accepted", False))
                    for item in temporal_active_repairs[row]
                ),
                "final_mask_count": int(
                    (x[row, prompt_len:] == int(mask_id)).sum().item()
                ),
                "repairs": temporal_active_repairs[row],
            }
            for row in range(batch_size)
        )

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
