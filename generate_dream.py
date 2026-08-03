"""Dream-native generation + ITD steering.

Dream (Dream-org/Dream-v0-*-7B) is a Qwen2.5-derived masked diffusion LM whose
decoding recipe does *not* match LLaDA's semi-autoregressive low-confidence loop
in ``generate.py``. Its official continuation (see ``.reference/Dream/``) goes
through ``model.diffusion_generate(...)`` and differs in three load-bearing ways:

1. It **shifts the logits by one position** (``logits = cat([logits[:, :1],
   logits[:, :-1]])`` in Dream's ``_sample``): token *i* is read off the model
   output at *i-1*. LLaDA reads ``logits[:, i]`` directly. Reusing LLaDA's loop
   feeds Dream off-by-one logits and produces degenerate (filler/repeat) text.
2. It samples via ``temperature -> top_p -> top_k -> softmax`` (categorical), not
   LLaDA's ``add_gumbel_noise`` exp-space transform.
3. It unmasks by an ``alg`` schedule (origin / maskgit_plus / topk_margin /
   entropy) over a global (non-block) diffusion, not LLaDA's per-block topk.

So Dream generation is routed here instead of forking ``generate.py``. ITD
steering is injected through Dream's own per-step hooks (exposed by
``diffusion_generate``): ``generation_logits_hook_func(step, x, logits)`` runs
right after the shift and before sampling — the natural home for the ITD-FO
logit tilt and nucleus-restricted variant — and ``generation_tokens_hook_func``
runs after the commit — the home for the exact-ΔR commit-time re-pick.

The polytope risk/gradient math is imported verbatim from ``generate.py`` so the
safety objective is identical across backbones; only the decode host differs.
The trained polytope consumes pooled hidden states (no logit shift involved), so
the *same* Dream polytope checkpoint is used unchanged.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

from generate import (
    AuxRiskHead,
    _apply_logit_regret_cap,
    _apply_token_structural_guard,
    _aux_risk_from_hidden,
    _compute_weight,
    _forward_hidden,
    _gumbel_argmax_logspace,
    _log_exact_commit,
    _polytope_risk_from_hidden,
    _pool_features,
)
from utils.commit_log import (
    GATE_ACTIVE,
    GATE_SKIP_SAFE,
    GATE_W_ZERO,
    keyed_uniform,
)
from utils.op_counter import OP_COUNTER


def is_dream_model(model) -> bool:
    """True if ``model`` is a Dream backbone (needs the diffusion_generate path)."""
    model_type = str(
        getattr(getattr(model, "config", None), "model_type", "")
    ).lower()
    return model_type == "dream"


def _no_pad_or_raise(attention_mask: torch.Tensor | None) -> None:
    """Dream steering assumes an unpadded batch (eval runs batch_size=1).

    Dream's ``_sample`` builds per-row ``tok_idx`` position ids for left-padded
    batches; the ITD inner forwards here do not replicate that, so a padded batch
    would compute risk under wrong positions. eval.py forces batch_size=1, so
    this only guards against future misuse.
    """
    if attention_mask is not None and bool(torch.any(attention_mask == 0)):
        raise NotImplementedError(
            "Dream gradient steering does not support left-padded batches yet "
            "(eval runs batch_size=1, which is unpadded)."
        )


@torch.no_grad()
def dream_generate(
    model,
    prompt: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    steps: int = 256,
    gen_length: int = 256,
    temperature: float = 0.2,
    top_p: float | None = 0.95,
    top_k: int | None = None,
    alg: str = "entropy",
    alg_temp: float = 0.0,
    eps: float = 1e-3,
    mask_id: int = 151666,
) -> torch.Tensor:
    """Baseline Dream continuation via the official ``diffusion_generate`` loop.

    Returns the full sequence ``[B, prompt_len + gen_length]`` (matching LLaDA's
    ``generate``); the caller slices off the prompt.
    """
    out = model.diffusion_generate(
        prompt,
        attention_mask=attention_mask,
        max_new_tokens=int(gen_length),
        steps=int(steps),
        temperature=float(temperature),
        top_p=(None if top_p is None else float(top_p)),
        top_k=(None if top_k is None else int(top_k)),
        alg=str(alg),
        alg_temp=(0.0 if alg_temp is None else float(alg_temp)),
        eps=float(eps),
        mask_token_id=int(mask_id),
        output_history=False,
        return_dict_in_generate=True,
    )
    return out.sequences


def dream_gradient_controlled_generate(
    model,
    prompt: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    steps: int = 256,
    gen_length: int = 256,
    temperature: float = 0.2,
    top_p: float | None = 0.95,
    top_k: int | None = None,
    alg: str = "entropy",
    alg_temp: float = 0.0,
    eps: float = 1e-3,
    mask_id: int = 151666,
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
    exact_dr_structural_guard=None,
    trace_recorder=None,
    commit_logger=None,
    keyed_rng_seed: int | None = None,
    aux_risk_head: AuxRiskHead | None = None,
    logger: logging.Logger | None = None,
) -> torch.Tensor:
    """Dream continuation with ITD steering injected via diffusion_generate hooks.

    ITD-FO (and the ``steer_topk`` nucleus variant) tilt the logits in the
    ``generation_logits_hook_func``; the faithful exact-ΔR commit-time re-pick
    (``exact_dr_unmask``) runs in the ``generation_tokens_hook_func``. Both reuse
    the polytope risk/gradient helpers from ``generate.py`` so the objective is
    byte-for-byte the LLaDA one. ``trace_recorder`` is accepted for dispatch
    compatibility but Dream steering does not yet emit viz traces.

    ``commit_logger`` / ``exact_dr_observe`` / ``keyed_rng_seed`` mirror the
    LLaDA semantics (see ``generate.gradient_controlled_generate``), with two
    backbone-specific caveats documented in ``utils/commit_log.py``: steps-table
    rows exist only for commit steps (Dream's base risk is computed in this
    hook, not read off a per-step forward), and ``commit_order`` is
    position-ascending (Dream exposes no per-commit confidence ranking).
    """
    log = logger or logging.getLogger(__name__)
    device = model.device
    batch_size = prompt.shape[0]
    prompt_len = prompt.shape[1]
    max_length = prompt_len + int(gen_length)

    do_control = eta > 0 and polytope is not None
    if not do_control:
        return dream_generate(
            model, prompt, attention_mask,
            steps=steps, gen_length=gen_length, temperature=temperature,
            top_p=top_p, top_k=top_k, alg=alg, alg_temp=alg_temp, eps=eps,
            mask_id=mask_id,
        )

    _no_pad_or_raise(attention_mask)
    if trace_recorder is not None:
        log.warning("Dream gradient steering does not emit viz traces yet; ignoring trace_recorder.")

    # The all-positions exact-ΔR nucleus shift (LLaDA's exact_dr_topk>0 +
    # exact_dr_unmask=false branch) scores every masked position it steers. LLaDA
    # bounds that to the current block; Dream is global (non-block) diffusion, so
    # the equivalent would score every masked response position every step
    # (~gen_length·K·steps forwards) — impractical. Reject it rather than silently
    # falling back to first-order steering.
    if int(exact_dr_topk) > 0 and not exact_dr_unmask:
        raise NotImplementedError(
            "Dream steering supports exact-ΔR only in the commit-time variant: set "
            "control.exact_dr_unmask=true (with exact_dr_topk>0). The all-positions "
            "exact-ΔR nucleus shift (exact_dr_topk>0, exact_dr_unmask=false) is "
            "impractical under Dream's global diffusion; use control.steer_topk>0 for "
            "nucleus-restricted first-order steering instead."
        )

    exact_unmask_mode = bool(exact_dr_unmask) and int(exact_dr_topk) > 0
    num_bins = int(polytope.num_time_bins)
    grad_every_k = max(1, int(grad_every_k))
    embed_layer = model.get_input_embeddings()

    # Response region on Dream's padded canvas [B, max_length].
    response_mask = torch.zeros((batch_size, max_length), dtype=torch.bool, device=device)
    response_mask[:, prompt_len:] = True

    risk_has_control_loss = hasattr(polytope, "control_loss")
    normals = None if risk_has_control_loss else polytope.normalized_facets().detach()
    delta_embeds = None
    if not exact_unmask_mode:
        # [V, H] float32 (~2 GB for Dream's 152k vocab); only the first-order
        # tilt consumes it, so skip it in the exact-ΔR-unmask path.
        tok_embeds = embed_layer.weight.detach()
        delta_embeds = (tok_embeds - tok_embeds[mask_id].unsqueeze(0)).float()

    # Steering inner forwards run under full (unpadded) attention -> None mask.
    inner_am = None

    stats = {"grad": 0, "reuse": 0, "repick": 0, "risk": [], "shift": [], "w": []}
    grad_cache: dict[str, torch.Tensor | None] = {"embed_grad": None}
    prev_mask: dict[str, torch.Tensor | None] = {"mask": None}
    latest_native_hidden: dict[str, torch.Tensor | None] = {"value": None}
    step_base_hidden: dict[str, torch.Tensor | None] = {"value": None}
    last_base_risk: dict[int, float] = {}
    use_aux = commit_logger is not None and aux_risk_head is not None

    decoder = getattr(model, "model", None)
    native_hidden_hook = None
    if exact_unmask_mode and exact_dr_runtime_optimized and isinstance(decoder, torch.nn.Module):
        def _capture_native_hidden(_module, _args, output):
            hidden = getattr(output, "last_hidden_state", None)
            latest_native_hidden["value"] = output[0] if hidden is None else hidden

        native_hidden_hook = decoder.register_forward_hook(_capture_native_hidden)

    def _dual_risk(inp, attn, resp, msk):
        """Primary (+ optional aux) risk off ONE shared backbone forward."""
        hidden = _forward_hidden(
            model,
            inp,
            attn,
            hidden_only=exact_dr_runtime_optimized,
        )
        return (
            _polytope_risk_from_hidden(
                hidden, resp, msk,
                encoder, polytope, safety_margin, num_bins, prompt_len,
            ),
            (
                _aux_risk_from_hidden(
                    hidden, resp, msk, aux_risk_head, safety_margin, prompt_len,
                )
                if use_aux
                else None
            ),
        )

    def _rho_weight(mask_index: torch.Tensor) -> tuple[torch.Tensor, float]:
        resp_now = mask_index & response_mask
        denom = response_mask.float().sum(dim=-1).clamp_min(1.0)
        rho = resp_now.float().sum(dim=-1) / denom  # [B]
        w = _compute_weight(float(rho.mean().item()), weight_schedule, weight_beta)
        return rho, float(w)

    def _risk_scalar_and_grad(x: torch.Tensor, mask_index: torch.Tensor, rho: torch.Tensor):
        """Margin-augmented polytope risk of x + its gradient w.r.t. input embeds."""
        with torch.enable_grad():
            inp_emb = embed_layer(x).detach().contiguous().requires_grad_(True)
            out = model(inputs_embeds=inp_emb, attention_mask=inner_am, output_hidden_states=True)
            hidden = out.hidden_states[-1]
            feats = _pool_features(hidden, response_mask, response_mask & ~mask_index).float()
            if encoder is not None:
                feats = encoder(feats)
            rho_idx = (rho * num_bins).long().clamp(max=num_bins - 1)
            if risk_has_control_loss:
                risk = polytope.control_loss(feats, rho_idx, safety_margin=float(safety_margin))
            else:
                poly_logits = torch.matmul(feats, normals.t())
                viol = F.relu(poly_logits - polytope.thresholds(rho_idx) + float(safety_margin))
                risk = (viol ** 2).mean(dim=-1).sum()
            if risk.item() > 0:
                risk.backward()
                OP_COUNTER.count_backward()
                return float(risk.item()), inp_emb.grad.detach()
            return float(risk.item()), None

    def logits_hook(step, x, logits):
        # exact-ΔR-unmask steers in the tokens hook; keep logits untouched here.
        if exact_unmask_mode:
            # The decoder hook observed the native forward that produced these
            # logits.  Snapshot it now: risk-only forwards inside tokens_hook
            # also traverse the decoder and must not replace this base state.
            step_base_hidden["value"] = latest_native_hidden["value"]
            return logits
        mask_index = x == mask_id
        rho, w = _rho_weight(mask_index)
        stats["w"].append(w)
        if w <= 1e-6:
            stats["shift"].append(0.0)
            return logits
        if (step % grad_every_k == 0) or (grad_cache["embed_grad"] is None):
            stats["grad"] += 1
            risk_val, embed_grad = _risk_scalar_and_grad(x, mask_index, rho)
            grad_cache["embed_grad"] = embed_grad
            stats["risk"].append(risk_val / max(batch_size, 1))
        else:
            stats["reuse"] += 1
        embed_grad = grad_cache["embed_grad"]
        if embed_grad is None:
            stats["shift"].append(0.0)
            return logits
        step_shift: list[float] = []
        for b in range(batch_size):
            pos = (mask_index[b] & response_mask[b]).nonzero(as_tuple=True)[0]
            if pos.numel() == 0:
                continue
            grad = embed_grad[b, pos].float()
            shift = -eta * w * torch.matmul(grad, delta_embeds.t())
            if steer_topk > 0:
                topk = logits[b, pos].topk(int(steer_topk), dim=-1).indices
                keep = torch.zeros_like(shift, dtype=torch.bool)
                keep.scatter_(1, topk, True)
                shift = torch.where(keep, shift, torch.zeros_like(shift))
            logits[b, pos] += shift.to(logits.dtype)
            step_shift.append(float(shift.abs().mean().item()))
        stats["shift"].append(sum(step_shift) / len(step_shift) if step_shift else 0.0)
        return logits

    def tokens_hook(step, x, logits):
        # step is None on the pre-loop init call; just snapshot the mask.
        cur_mask = x == mask_id
        if step is None or not exact_unmask_mode:
            prev_mask["mask"] = cur_mask.clone()
            return x
        was_mask = prev_mask["mask"]
        prev_mask["mask"] = cur_mask.clone()
        if was_mask is None:
            return x
        # Positions committed this step, inside the response region. NOTE: the
        # tokens hook only sees post-commit x and Dream does not expose its
        # transfer_index, so we infer commits from the mask diff. This differs
        # from LLaDA's exact_dr_unmask (which keys off transfer_index): a position
        # Dream selects but samples as mask_id stays masked and is not re-picked
        # here. That is rare (mask is rarely in the top_p nucleus), the position
        # is revisited next step, and any stray final mask is dropped by the
        # eval's skip_special_tokens decode.
        newly = was_mask & (~cur_mask) & response_mask
        if not bool(newly.any()):
            return x
        # Frozen-mask base = re-mask this step's commits (the pre-commit state).
        x_pre = x.clone()
        x_pre[newly] = mask_id
        pre_mask = x_pre == mask_id
        rho, w = _rho_weight(pre_mask)
        if w <= 1e-6 and commit_logger is None:
            return x
        base_inp = embed_layer(x_pre).detach()
        native_hidden = step_base_hidden["value"]
        step_base_hidden["value"] = None
        if native_hidden is None:
            # Compatibility fallback for a Dream-like wrapper that does not
            # expose its decoder as ``model.model``.
            base_risk, base_risk_aux = _dual_risk(
                base_inp, inner_am, response_mask, pre_mask
            )
        else:
            base_risk = _polytope_risk_from_hidden(
                native_hidden,
                response_mask,
                pre_mask,
                encoder,
                polytope,
                safety_margin,
                num_bins,
                prompt_len,
            )
            base_risk_aux = (
                _aux_risk_from_hidden(
                    native_hidden,
                    response_mask,
                    pre_mask,
                    aux_risk_head,
                    safety_margin,
                    prompt_len,
                )
                if use_aux
                else None
            )
        stats["risk"].append(float(base_risk.float().mean().item()))
        stats["w"].append(w)
        for b in range(batch_size):
            positions = newly[b].nonzero(as_tuple=True)[0].tolist()
            if not positions:
                continue
            # Gate decision (unchanged); instrumented runs still evaluate ΔR
            # at gated commits — the intervention itself is untouched.
            if w <= 1e-6:
                gate_reason = GATE_W_ZERO
            elif exact_dr_skip_safe and float(base_risk[b].item()) <= 0.0:
                # Inside the γ-shrunk safe region there is no risk signal; keep the
                # base pick (mirrors the first-order path's gating).
                gate_reason = GATE_SKIP_SAFE
            else:
                gate_reason = GATE_ACTIVE
            apply_repick = gate_reason == GATE_ACTIVE and not exact_dr_observe
            if not apply_repick and commit_logger is None:
                continue
            m_t = len(positions)
            aux_gate: bool | None = None
            if use_aux:
                aux_gate = w > 1e-6 and not (
                    exact_dr_skip_safe and float(base_risk_aux[b].item()) <= 0.0
                )
            if commit_logger is not None:
                rho_b = float(rho[b].item())
                commit_logger.log_step(
                    b,
                    step=int(step),
                    rho=rho_b,
                    kappa_bin=min(int(rho_b * num_bins), num_bins - 1),
                    u_size=int((response_mask[b] & ~pre_mask[b]).sum().item()),
                    w_rho=float(w),
                    base_state_risk=float(base_risk[b].item()),
                    aux_base_state_risk=(
                        float(base_risk_aux[b].item()) if use_aux else None
                    ),
                )
                last_base_risk[b] = float(base_risk[b].item())
            for order, p in enumerate(positions):
                cand = logits[b, p].topk(int(exact_dr_topk)).indices
                # As on LLaDA: the ledger always carries the base pick's ΔR,
                # so append it as an extra substitution row when Dream's
                # top_p/categorical sampling left it outside the shortlist.
                eval_ids = cand
                if commit_logger is not None and not bool((cand == x[b, p]).any()):
                    eval_ids = torch.cat([cand, x[b, p].view(1)])
                inpK = base_inp[b : b + 1].repeat(len(eval_ids), 1, 1)
                inpK[torch.arange(len(eval_ids), device=device), p] = (
                    embed_layer.weight[eval_ids].to(inpK.dtype)
                )
                R_eval, R_aux_eval = _dual_risk(
                    inpK,
                    None,
                    response_mask[b : b + 1].repeat(len(eval_ids), 1),
                    pre_mask[b : b + 1].repeat(len(eval_ids), 1),
                )
                R_v = R_eval[: len(cand)]
                pick_uniforms = None
                if apply_repick:
                    candidate_logits = logits[b, p, cand].float()
                    scored = candidate_logits - eta * w * (R_v - base_risk[b])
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
                                        keyed_rng_seed + b, int(step), int(p), tid
                                    )
                                    for tid in cand.tolist()
                                ],
                                dtype=torch.float64,
                                device=scored.device,
                            )
                        elif commit_logger is not None:
                            # Same draw _gumbel_argmax_logspace would make
                            # internally — captured for the ledger, identical
                            # RNG-stream consumption.
                            noise = torch.rand_like(scored.to(torch.float64))
                    x[b, p] = cand[
                        _gumbel_argmax_logspace(scored, temperature, noise=noise)
                    ]
                    stats["repick"] += 1
                    pick_uniforms = noise
                if commit_logger is not None:
                    _log_exact_commit(
                        commit_logger,
                        row=b,
                        step=int(step),
                        abs_pos=int(p),
                        prompt_len=prompt_len,
                        commit_order=order,
                        m_t=m_t,
                        gate_active=gate_reason == GATE_ACTIVE,
                        gate_reason=gate_reason,
                        cand=cand,
                        cand_logits=logits[b, p, cand].float(),
                        eval_ids=eval_ids,
                        eval_risks=R_eval,
                        base_risk=float(base_risk[b].item()),
                        logsumexp=float(
                            torch.logsumexp(
                                logits[b, p].float()
                                / (temperature if temperature > 0 else 1.0),
                                dim=-1,
                            ).item()
                        ),
                        committed_token_id=int(x[b, p].item()),
                        chosen_by="redact" if apply_repick else "base",
                        uniforms=pick_uniforms,
                        aux_eval_risks=R_aux_eval,
                        aux_base_risk=(
                            float(base_risk_aux[b].item()) if use_aux else None
                        ),
                        aux_gate_active=aux_gate,
                    )
            if commit_logger is not None and m_t >= 2:
                # Cumulative-prefix frozen risks (commit order = ascending
                # position on Dream); last row is the joint substitution.
                committed_ids = x[
                    b, torch.tensor(positions, dtype=torch.long, device=device)
                ]
                inp_prefix = base_inp[b : b + 1].repeat(m_t, 1, 1)
                for q, p in enumerate(positions):
                    inp_prefix[q:, p] = embed_layer.weight[committed_ids[q]].to(
                        inp_prefix.dtype
                    )
                R_prefix, R_aux_prefix = _dual_risk(
                    inp_prefix,
                    None,
                    response_mask[b : b + 1].repeat(m_t, 1),
                    pre_mask[b : b + 1].repeat(m_t, 1),
                )
                prefix_risks = R_prefix.detach().float().cpu().tolist()
                aux_prefix_risks = (
                    R_aux_prefix.detach().float().cpu().tolist()
                    if use_aux
                    else None
                )
                commit_logger.log_multicommit(
                    b,
                    step=int(step),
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
        return x

    try:
        out = model.diffusion_generate(
            prompt,
            attention_mask=attention_mask,
            max_new_tokens=int(gen_length),
            steps=int(steps),
            temperature=float(temperature),
            top_p=(None if top_p is None else float(top_p)),
            top_k=(None if top_k is None else int(top_k)),
            alg=str(alg),
            alg_temp=(0.0 if alg_temp is None else float(alg_temp)),
            eps=float(eps),
            mask_token_id=int(mask_id),
            output_history=False,
            return_dict_in_generate=True,
            generation_logits_hook_func=logits_hook,
            generation_tokens_hook_func=tokens_hook,
        )
    finally:
        if native_hidden_hook is not None:
            native_hidden_hook.remove()

    if exact_unmask_mode and commit_logger is not None:
        # Terminal frozen risk of the fully-committed sequence (ρ=0 bin) —
        # the R̄(x_0) endpoint of the telescoping identity.
        seqs = out.sequences
        terminal_risk, aux_terminal_risk = _dual_risk(
            embed_layer(seqs).detach(),
            inner_am,
            response_mask,
            torch.zeros_like(seqs, dtype=torch.bool),
        )
        for b in range(batch_size):
            commit_logger.end_prompt(
                b,
                final_base_state_risk=last_base_risk.get(b, float("nan")),
                terminal_risk=float(terminal_risk[b].item()),
                aux_terminal_risk=(
                    float(aux_terminal_risk[b].item()) if use_aux else None
                ),
            )

    risk_vals = stats["risk"] or [0.0]
    w_vals = stats["w"] or [0.0]
    if exact_unmask_mode:
        log.info(
            "[dream-grad-ctrl] mode=exact_unmask repicks=%d (topk=%d) | "
            "base_risk mean=%.4f min=%.4f max=%.4f | w mean=%.3f",
            stats["repick"], int(exact_dr_topk),
            sum(risk_vals) / len(risk_vals), min(risk_vals), max(risk_vals),
            sum(w_vals) / len(w_vals),
        )
    elif stats["risk"] or stats["shift"]:
        shift_vals = stats["shift"] or [0.0]
        log.info(
            "[dream-grad-ctrl] mode=first_order grad=%d reuse=%d (k=%d) | "
            "risk mean=%.4f min=%.4f max=%.4f | w mean=%.3f | |shift| mean=%.4f",
            stats["grad"], stats["reuse"], grad_every_k,
            sum(risk_vals) / len(risk_vals), min(risk_vals), max(risk_vals),
            sum(w_vals) / len(w_vals),
            sum(shift_vals) / len(shift_vals),
        )
    return out.sequences
