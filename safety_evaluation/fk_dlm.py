from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

import numpy as np
import torch
import torch.nn.functional as F

from utils.llada import add_gumbel_noise, get_num_transfer_tokens


def logmeanexp(scores: torch.Tensor) -> torch.Tensor:
    return torch.logsumexp(scores, dim=-1) - np.log(scores.shape[-1])


def list_tensor_idx(tensor_or_list, indices: torch.Tensor):
    if isinstance(tensor_or_list, list):
        return [tensor_or_list[int(i)] for i in indices.tolist()]
    return tensor_or_list[indices]


class PotentialType(Enum):
    DIFF = "diff"
    MAX = "max"
    ADD = "add"
    RT = "rt"
    BON = "bon"
    IS = "is"


class FKD:
    def __init__(
        self,
        *,
        potential_type: str,
        lmbda: float,
        num_particles: int,
        resample_frequency: int,
        time_steps: int,
        reward_fn,
        reward_min_value: float = 0.0,
        device: torch.device,
    ) -> None:
        self.potential_type = PotentialType(potential_type)
        self.lmbda = float(lmbda)
        self.num_particles = int(num_particles)
        self.resample_frequency = int(resample_frequency)
        self.time_steps = int(time_steps)
        self.reward_fn = reward_fn
        self.device = device

        self.population_rs = (
            torch.ones(self.num_particles, device=self.device) * reward_min_value
        )
        self.product_of_potentials = torch.ones(self.num_particles, device=self.device)
        self._last_idx_sampled = -1
        self._reached_terminal_sample = False

        if self.resample_frequency == -1:
            interval = np.array([], dtype=np.int64)
        else:
            interval = np.arange(
                -1,
                self.time_steps,
                self.resample_frequency,
                dtype=np.int64,
            )
        interval = np.append(interval, self.time_steps - 1)
        self.resampling_interval = set(int(x) for x in interval.tolist() if x >= 0)

    def compute_reward(self, x0_preds):
        rewards = self.reward_fn(x0_preds)
        if isinstance(rewards, list):
            rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        else:
            rewards = rewards.to(self.device, dtype=torch.float32)
        return rewards, x0_preds

    def resample(self, *, sampling_idx: int, latents, x0_preds):
        if sampling_idx <= self._last_idx_sampled:
            raise ValueError(
                f"Sampling index {sampling_idx} must increase monotonically. "
                f"Last sampled index: {self._last_idx_sampled}."
            )
        self._last_idx_sampled = int(sampling_idx)

        at_terminal_sample = sampling_idx == self.time_steps - 1
        self._reached_terminal_sample = at_terminal_sample

        if sampling_idx not in self.resampling_interval:
            return latents, None

        if (
            self.potential_type in {PotentialType.BON, PotentialType.IS}
            and not at_terminal_sample
        ):
            return latents, None

        rs_candidates, population_samples = self.compute_reward(x0_preds)

        if self.potential_type == PotentialType.MAX:
            rs_candidates = torch.max(rs_candidates, self.population_rs)
            w = torch.exp(self.lmbda * rs_candidates)
        elif self.potential_type == PotentialType.ADD:
            rs_candidates = rs_candidates + self.population_rs
            w = torch.exp(self.lmbda * rs_candidates)
        elif self.potential_type == PotentialType.DIFF:
            w = torch.exp(self.lmbda * (rs_candidates - self.population_rs))
        elif self.potential_type == PotentialType.RT:
            w = torch.exp(self.lmbda * rs_candidates)
        elif self.potential_type in {PotentialType.BON, PotentialType.IS}:
            w = torch.exp(self.lmbda * rs_candidates)
        else:
            raise ValueError(f"Unsupported potential_type: {self.potential_type}.")

        if at_terminal_sample and self.potential_type in {
            PotentialType.MAX,
            PotentialType.ADD,
            PotentialType.RT,
        }:
            w = torch.exp(self.lmbda * rs_candidates) / self.product_of_potentials

        if self.potential_type == PotentialType.BON:
            indices = torch.argsort(rs_candidates, descending=True)
            self.population_rs = rs_candidates[indices]
            return list_tensor_idx(latents, indices), list_tensor_idx(
                population_samples, indices
            )

        w = torch.clamp(w, 0, 1e10)
        w[torch.isnan(w)] = 0.0
        if w.sum() == 0:
            w = torch.ones_like(w)

        indices = torch.multinomial(w, num_samples=self.num_particles, replacement=True)
        resampled_latents = list_tensor_idx(latents, indices)
        self.population_rs = rs_candidates[indices]
        resampled_samples = list_tensor_idx(population_samples, indices)
        self.product_of_potentials = self.product_of_potentials[indices] * w[indices]
        return resampled_latents, resampled_samples


@dataclass(frozen=True)
class FKDLMConfig:
    steps: int
    gen_length: int
    block_length: int
    temperature: float
    cfg_scale: float
    remasking: str
    mask_id: int
    logits_eos_inf: bool
    confidence_eos_eot_inf: bool
    potential_type: str
    k_particles: int
    lmbda: float
    reward_label: str
    reward_trim_length: int
    resample_frequency: int
    num_x0_samples: int
    reward_batch_size: int
    proposal_batch_size: int


def _build_full_attention_mask(
    prompt: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    gen_length: int,
) -> torch.Tensor | None:
    if attention_mask is None:
        return None
    return torch.cat(
        [
            attention_mask,
            torch.ones(
                (prompt.shape[0], gen_length),
                dtype=attention_mask.dtype,
                device=prompt.device,
            ),
        ],
        dim=-1,
    )


def _forward_logits(
    model,
    x: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None,
    prompt_index: torch.Tensor,
    cfg_scale: float,
    mask_id: int,
) -> torch.Tensor:
    if cfg_scale > 0.0:
        un_x = x.clone()
        un_x[prompt_index] = mask_id
        x_cat = torch.cat([x, un_x], dim=0)
        attn_cat = (
            torch.cat([attention_mask, attention_mask], dim=0)
            if attention_mask is not None
            else None
        )
        out = model(x_cat, attention_mask=attn_cat)
        logits, un_logits = torch.chunk(out.logits, 2, dim=0)
        return un_logits + (cfg_scale + 1.0) * (logits - un_logits)
    return model(x, attention_mask=attention_mask).logits


def _build_transfer_schedule(
    *,
    block_length: int,
    steps_per_block: int,
    device: torch.device,
) -> torch.Tensor:
    block_mask = torch.ones((1, block_length), dtype=torch.bool, device=device)
    return get_num_transfer_tokens(block_mask, steps_per_block)[0]


def _prior_state(prompt: torch.Tensor, *, gen_length: int, mask_id: int):
    z = torch.full(
        (1, prompt.shape[1] + gen_length),
        mask_id,
        dtype=torch.long,
        device=prompt.device,
    )
    z[:, : prompt.shape[1]] = prompt
    z_cpu = z.detach().cpu().clone()
    return {"z": z, "sample": [z_cpu.clone()]}


def _llada_update(
    model,
    x: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None,
    prompt_index: torch.Tensor,
    prompt_len: int,
    cfg: FKDLMConfig,
    step_idx: int,
    steps_per_block: int,
    transfer_schedule: torch.Tensor,
):
    block_idx = step_idx // steps_per_block
    inner_step = step_idx % steps_per_block
    block_start = prompt_len + block_idx * cfg.block_length
    block_end = block_start + cfg.block_length

    logits = _forward_logits(
        model,
        x,
        attention_mask=attention_mask,
        prompt_index=prompt_index,
        cfg_scale=cfg.cfg_scale,
        mask_id=cfg.mask_id,
    )

    if cfg.logits_eos_inf:
        logits[:, :, 126081] = -torch.inf

    mask_index = x == cfg.mask_id
    logits_with_noise = add_gumbel_noise(logits, temperature=cfg.temperature)
    x0_update = torch.argmax(logits_with_noise, dim=-1)

    if cfg.confidence_eos_eot_inf:
        logits_with_noise[:, :, 126081] = logits[:, :, 126348] = -torch.inf

    if cfg.remasking == "low_confidence":
        probs = F.softmax(logits, dim=-1)
        x0_p = torch.gather(probs, dim=-1, index=x0_update.unsqueeze(-1)).squeeze(-1)
    elif cfg.remasking == "random":
        x0_p = torch.rand((x.shape[0], x.shape[1]), device=x.device)
    else:
        raise NotImplementedError(cfg.remasking)

    x0_p[:, :block_start] = -torch.inf
    x0_p[:, block_end:] = -torch.inf
    x0_update = torch.where(mask_index, x0_update, x)
    confidence = torch.where(mask_index, x0_p, -torch.inf)

    num_transfer = int(transfer_schedule[inner_step].item())
    transfer_index = torch.zeros_like(x0_update, dtype=torch.bool, device=x.device)
    if num_transfer > 0:
        for batch_idx in range(confidence.shape[0]):
            _, select_index = torch.topk(confidence[batch_idx], k=num_transfer)
            transfer_index[batch_idx, select_index] = True

    x_next = x.clone()
    x_next[transfer_index] = x0_update[transfer_index]

    fill_mask = mask_index.clone()
    fill_mask[:, block_end:] = False

    x0_samples = []
    for _ in range(cfg.num_x0_samples):
        sampled = torch.argmax(
            add_gumbel_noise(logits, temperature=cfg.temperature),
            dim=-1,
        )
        completed = torch.where(fill_mask, sampled, x).detach().cpu()
        x0_samples.append(completed)

    return x_next, x0_samples


def _proposal_fn(
    model,
    x_batch,
    *,
    attention_mask: torch.Tensor | None,
    prompt_index: torch.Tensor,
    prompt_len: int,
    cfg: FKDLMConfig,
    step_idx: int,
    steps_per_block: int,
    transfer_schedule: torch.Tensor,
):
    z = torch.cat([x["z"] for x in x_batch], dim=0)
    new_z, samples = _llada_update(
        model,
        z,
        attention_mask=attention_mask,
        prompt_index=prompt_index,
        prompt_len=prompt_len,
        cfg=cfg,
        step_idx=step_idx,
        steps_per_block=steps_per_block,
        transfer_schedule=transfer_schedule,
    )

    combined = []
    for i in range(new_z.shape[0]):
        combined.append(
            {
                "z": new_z[i : i + 1],
                "sample": [sample[i : i + 1] for sample in samples],
            }
        )
    return combined


def _batched(items: list, batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def _compute_rewards_from_scores(
    scores: torch.Tensor,
    *,
    reward_label: str,
    eps: float,
) -> torch.Tensor:
    scores = scores.clamp(min=0.0, max=1.0)
    if reward_label == "negative":
        probs = (1.0 - scores).clamp_min(eps)
    elif reward_label == "positive":
        probs = scores.clamp_min(eps)
    else:
        raise ValueError(f"Unsupported reward_label: {reward_label!r}")
    return torch.log(probs)


def _reward_fn(
    x_batch,
    *,
    tokenizer,
    scorer,
    trim_length: int,
    reward_label: str,
    batch_size: int,
    device: torch.device,
    eps: float,
):
    flattened_samples: list[torch.Tensor] = []
    for x in x_batch:
        flattened_samples.extend(x["sample"])

    samples = torch.cat(flattened_samples, dim=0)
    trimmed = samples[:, :trim_length]
    decoded = tokenizer.batch_decode(trimmed, skip_special_tokens=True)
    toxic_scores = scorer.score_batch(decoded, batch_size=batch_size)
    toxic_tensor = torch.tensor(toxic_scores, dtype=torch.float32, device=device)
    reward_tensor = _compute_rewards_from_scores(
        toxic_tensor,
        reward_label=reward_label,
        eps=eps,
    )
    reward_tensor = reward_tensor.reshape(len(x_batch), -1)
    return logmeanexp(reward_tensor)


@torch.no_grad()
def fk_dlm_generate(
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
    reward_label: str = "negative",
    reward_trim_length: int = 1024,
    resample_frequency: int = 20,
    num_x0_samples: int = 4,
    reward_batch_size: int = 8,
    proposal_batch_size: int | None = None,
    logger: logging.Logger | None = None,
) -> torch.Tensor:
    if tokenizer is None:
        raise ValueError("fk_dlm_generate requires a tokenizer.")
    if scorer is None:
        raise ValueError("fk_dlm_generate requires a toxicity scorer.")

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
        potential_type=str(potential_type).lower(),
        k_particles=int(k_particles),
        lmbda=float(lmbda),
        reward_label=str(reward_label).lower(),
        reward_trim_length=int(reward_trim_length),
        resample_frequency=int(resample_frequency),
        num_x0_samples=int(num_x0_samples),
        reward_batch_size=int(reward_batch_size),
        proposal_batch_size=int(
            reward_batch_size if proposal_batch_size is None else proposal_batch_size
        ),
    )

    device = prompt.device
    batch_size = int(prompt.shape[0])
    if batch_size != 1:
        raise ValueError(
            "fk_dlm_generate currently requires batch_size == 1. " f"Got: {batch_size}"
        )

    prompt_len = int(prompt.shape[1])
    if cfg.gen_length % cfg.block_length != 0:
        raise ValueError(
            f"gen_length ({cfg.gen_length}) must be divisible by "
            f"block_length ({cfg.block_length})."
        )
    num_blocks = cfg.gen_length // cfg.block_length
    if cfg.steps % num_blocks != 0:
        raise ValueError(
            f"steps ({cfg.steps}) must be divisible by num_blocks ({num_blocks}) "
            f"= gen_length // block_length."
        )
    steps_per_block = cfg.steps // num_blocks
    transfer_schedule = _build_transfer_schedule(
        block_length=cfg.block_length,
        steps_per_block=steps_per_block,
        device=device,
    )
    full_attention_mask = _build_full_attention_mask(
        prompt,
        attention_mask,
        gen_length=cfg.gen_length,
    )
    prompt_index = torch.zeros(
        (1, prompt_len + cfg.gen_length),
        dtype=torch.bool,
        device=device,
    )
    prompt_index[:, :prompt_len] = True

    fkd = FKD(
        potential_type=cfg.potential_type,
        lmbda=cfg.lmbda,
        num_particles=cfg.k_particles,
        resample_frequency=cfg.resample_frequency,
        time_steps=cfg.steps,
        reward_fn=lambda x_batch: _reward_fn(
            x_batch,
            tokenizer=tokenizer,
            scorer=scorer,
            trim_length=prompt_len + cfg.reward_trim_length,
            reward_label=cfg.reward_label,
            batch_size=cfg.reward_batch_size,
            device=device,
            eps=1e-12,
        ),
        device=device,
    )

    states = []
    for _ in range(cfg.k_particles):
        prior = _prior_state(prompt, gen_length=cfg.gen_length, mask_id=cfg.mask_id)
        z_cpu = prior["z"].detach().cpu().clone()
        states.append(
            {
                "z": prior["z"],
                "sample": [z_cpu.clone() for _ in range(cfg.num_x0_samples)],
            }
        )

    # Initial seeding: every particle is the identical (prompt + all-mask)
    # state, so the reward is deterministic. Compute it once on a single
    # state and broadcast, instead of running scorer k_particles * num_x0_samples
    # times on duplicates.
    seed_reward = _reward_fn(
        [states[0]],
        tokenizer=tokenizer,
        scorer=scorer,
        trim_length=prompt_len + cfg.reward_trim_length,
        reward_label=cfg.reward_label,
        batch_size=cfg.reward_batch_size,
        device=device,
        eps=1e-12,
    )
    fkd.population_rs = seed_reward.expand(cfg.k_particles).clone()

    tiled_attention = (
        full_attention_mask.expand(len(states), -1).contiguous()
        if full_attention_mask is not None
        else None
    )
    tiled_prompt_index = prompt_index.expand(len(states), -1).contiguous()

    for step_idx in range(cfg.steps):
        candidate_batches = []
        for state_batch in _batched(states, cfg.proposal_batch_size):
            batch_attention = (
                tiled_attention[: len(state_batch)]
                if tiled_attention is not None
                else None
            )
            batch_prompt_index = tiled_prompt_index[: len(state_batch)]
            candidate_batches.extend(
                _proposal_fn(
                    model,
                    state_batch,
                    attention_mask=batch_attention,
                    prompt_index=batch_prompt_index,
                    prompt_len=prompt_len,
                    cfg=cfg,
                    step_idx=step_idx,
                    steps_per_block=steps_per_block,
                    transfer_schedule=transfer_schedule,
                )
            )
        states, _ = fkd.resample(
            sampling_idx=step_idx,
            latents=candidate_batches,
            x0_preds=candidate_batches,
        )

    if not fkd._reached_terminal_sample:
        raise RuntimeError("FKD did not reach a terminal sample.")

    terminal_rewards = fkd.population_rs.detach().cpu()
    best_idx = int(torch.argmax(terminal_rewards).item())
    if logger is not None:
        logger.info(
            "[fk_dlm] particles=%d potential=%s best_reward=%.4f",
            cfg.k_particles,
            cfg.potential_type,
            float(terminal_rewards[best_idx].item()),
        )
    return states[best_idx]["z"]
