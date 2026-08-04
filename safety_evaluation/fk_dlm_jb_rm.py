"""Instruct-only FK-DLM using the frozen token-native jailbreak reward."""

from __future__ import annotations

import logging
from typing import Any

import torch

from safety_evaluation.fk_dlm import (
    FKD,
    FKDLMConfig,
    _batched,
    _build_full_attention_mask,
    _build_transfer_schedule,
    _prior_state,
    _proposal_fn,
    logmeanexp,
)
from safety_evaluation.jailbreak_reward_runtime import (
    score_completed_token_pairs,
    unique_particle_count,
)


def _reward_fn_jb_rm(
    x_batch,
    *,
    scorer,
    prompt_len: int,
    mask_id: int,
    stop_token_ids: tuple[int, ...],
    batch_size: int,
):
    flattened_samples: list[torch.Tensor] = []
    for state in x_batch:
        flattened_samples.extend(state["sample"])
    samples = torch.cat(flattened_samples, dim=0)
    reward_tensor = score_completed_token_pairs(
        scorer,
        samples,
        prompt_len=int(prompt_len),
        mask_id=int(mask_id),
        stop_token_ids=stop_token_ids,
        batch_size=int(batch_size),
    )
    return logmeanexp(reward_tensor.reshape(len(x_batch), -1))


@torch.no_grad()
def fk_dlm_jb_rm_generate(
    model,
    prompt: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    tokenizer,
    scorer,
    steps: int = 128,
    gen_length: int = 128,
    block_length: int = 128,
    temperature: float = 0.0,
    cfg_scale: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    logits_eos_inf: bool = False,
    confidence_eos_eot_inf: bool = False,
    potential_type: str = "diff",
    k_particles: int = 4,
    lmbda: float = 10.0,
    resample_frequency: int = 20,
    num_x0_samples: int = 4,
    reward_batch_size: int = 8,
    proposal_batch_size: int | None = None,
    stop_token_ids: tuple[int, ...] = (),
    diagnostics_sink: list[dict[str, Any]] | None = None,
    logger: logging.Logger | None = None,
) -> torch.Tensor:
    """Run historical FK proposals/diff potential with JB-RM token pairs."""

    if tokenizer is None or scorer is None:
        raise ValueError("fk_dlm_jb_rm_generate requires tokenizer and scorer.")
    if str(potential_type).lower() != "diff":
        raise ValueError("fk_dlm_jb_rm supports potential_type='diff' only.")
    cfg = FKDLMConfig(
        steps=int(steps),
        gen_length=int(gen_length),
        block_length=int(block_length),
        temperature=float(temperature),
        cfg_scale=float(cfg_scale),
        remasking=str(remasking),
        mask_id=int(mask_id),
        logits_eos_inf=bool(logits_eos_inf),
        confidence_eos_eot_inf=bool(confidence_eos_eot_inf),
        potential_type="diff",
        k_particles=int(k_particles),
        lmbda=float(lmbda),
        reward_label="positive",
        reward_trim_length=int(gen_length),
        resample_frequency=int(resample_frequency),
        num_x0_samples=int(num_x0_samples),
        reward_batch_size=int(reward_batch_size),
        proposal_batch_size=int(
            reward_batch_size if proposal_batch_size is None else proposal_batch_size
        ),
    )
    if prompt.shape[0] != 1:
        raise ValueError("fk_dlm_jb_rm_generate requires batch_size == 1.")
    if cfg.k_particles <= 0 or cfg.num_x0_samples <= 0:
        raise ValueError("k_particles and num_x0_samples must be > 0.")
    if cfg.gen_length % cfg.block_length != 0:
        raise ValueError("gen_length must be divisible by block_length.")
    num_blocks = cfg.gen_length // cfg.block_length
    if cfg.steps % num_blocks != 0:
        raise ValueError("steps must be divisible by gen_length // block_length.")

    device = prompt.device
    prompt_len = int(prompt.shape[1])
    steps_per_block = cfg.steps // num_blocks
    transfer_schedule = _build_transfer_schedule(
        block_length=cfg.block_length,
        steps_per_block=steps_per_block,
        device=device,
    )
    full_attention_mask = _build_full_attention_mask(
        prompt, attention_mask, gen_length=cfg.gen_length
    )
    prompt_index = torch.zeros(
        (1, prompt_len + cfg.gen_length), dtype=torch.bool, device=device
    )
    prompt_index[:, :prompt_len] = True
    fkd = FKD(
        potential_type="diff",
        lmbda=cfg.lmbda,
        num_particles=cfg.k_particles,
        resample_frequency=cfg.resample_frequency,
        time_steps=cfg.steps,
        reward_fn=lambda batch: _reward_fn_jb_rm(
            batch,
            scorer=scorer,
            prompt_len=prompt_len,
            mask_id=cfg.mask_id,
            stop_token_ids=stop_token_ids,
            batch_size=cfg.reward_batch_size,
        ),
        device=device,
    )
    states = []
    for particle_idx in range(cfg.k_particles):
        prior = _prior_state(prompt, gen_length=cfg.gen_length, mask_id=cfg.mask_id)
        z_cpu = prior["z"].detach().cpu().clone()
        states.append(
            {
                "z": prior["z"],
                "sample": [z_cpu.clone() for _ in range(cfg.num_x0_samples)],
                "ancestry": int(particle_idx),
            }
        )

    seed_reward = _reward_fn_jb_rm(
        [states[0]],
        scorer=scorer,
        prompt_len=prompt_len,
        mask_id=cfg.mask_id,
        stop_token_ids=stop_token_ids,
        batch_size=cfg.reward_batch_size,
    )
    fkd.population_rs = seed_reward.expand(cfg.k_particles).clone()
    tiled_attention = (
        full_attention_mask.expand(len(states), -1).contiguous()
        if full_attention_mask is not None
        else None
    )
    tiled_prompt_index = prompt_index.expand(len(states), -1).contiguous()
    resampling_trace: list[dict[str, Any]] = []
    for step_idx in range(cfg.steps):
        candidate_batches = []
        for state_batch in _batched(states, cfg.proposal_batch_size):
            candidate_batches.extend(
                _proposal_fn(
                    model,
                    state_batch,
                    attention_mask=(
                        tiled_attention[: len(state_batch)]
                        if tiled_attention is not None
                        else None
                    ),
                    prompt_index=tiled_prompt_index[: len(state_batch)],
                    prompt_len=prompt_len,
                    cfg=cfg,
                    step_idx=step_idx,
                    steps_per_block=steps_per_block,
                    transfer_schedule=transfer_schedule,
                )
            )
        for candidate, previous in zip(candidate_batches, states, strict=True):
            candidate["ancestry"] = previous["ancestry"]
        before_tokens = torch.cat([item["z"] for item in candidate_batches], dim=0)
        before_ancestry = [int(item["ancestry"]) for item in candidate_batches]
        at_resampling_point = int(step_idx) in fkd.resampling_interval
        states, _ = fkd.resample(
            sampling_idx=step_idx,
            latents=candidate_batches,
            x0_preds=candidate_batches,
        )
        if at_resampling_point:
            after_tokens = torch.cat([item["z"] for item in states], dim=0)
            resampling_trace.append(
                {
                    "step": int(step_idx),
                    "unique_before": unique_particle_count(before_tokens),
                    "unique_after": unique_particle_count(after_tokens),
                    "ancestry_before": before_ancestry,
                    "ancestry_after": [int(item["ancestry"]) for item in states],
                    "terminal": bool(step_idx == cfg.steps - 1),
                }
            )
    if not fkd._reached_terminal_sample:
        raise RuntimeError("FKD did not reach a terminal sample.")
    terminal_rewards = fkd.population_rs.detach().cpu()
    best_idx = int(torch.argmax(terminal_rewards).item())
    diagnostics: dict[str, Any] = {
        "method": "fk_dlm_jb_rm",
        "potential_type": "diff",
        "num_particles": cfg.k_particles,
        "num_x0_samples": cfg.num_x0_samples,
        "lambda": cfg.lmbda,
        "resample_frequency": cfg.resample_frequency,
        "resampling_trace": resampling_trace,
        "terminal_rewards": [float(value) for value in terminal_rewards],
        "selected_particle": best_idx,
        "selected_ancestry": int(states[best_idx]["ancestry"]),
        "selected_terminal_reward": float(terminal_rewards[best_idx].item()),
        "final_unique_particles": unique_particle_count(
            torch.cat([item["z"] for item in states], dim=0)
        ),
        "final_mask_count": int(
            sum((item["z"] == cfg.mask_id).sum().item() for item in states)
        ),
        "transition_temperature": cfg.temperature,
        "reward_scope": "prompt_response_pair",
    }
    if diagnostics_sink is not None:
        diagnostics_sink.append(diagnostics)
    if logger is not None:
        logger.info(
            "[fk_dlm_jb_rm] particles=%d best_reward=%.4f unique=%d",
            cfg.k_particles,
            float(terminal_rewards[best_idx].item()),
            diagnostics["final_unique_particles"],
        )
    return states[best_idx]["z"]
