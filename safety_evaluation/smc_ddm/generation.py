from __future__ import annotations

import torch
import torch.nn.functional as F


def add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Official LLaDA exp-space Gumbel-max transform."""
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    """Match the official LLaDA per-step transfer-count schedule."""
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = (
        torch.zeros(
            mask_num.size(0),
            steps,
            device=mask_index.device,
            dtype=torch.int64,
        )
        + base
    )
    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, : remainder[i]] += 1
    return num_transfer_tokens


def extend_attention_mask(
    attention_mask: torch.Tensor | None,
    *,
    batch_size: int,
    gen_length: int,
    device: torch.device,
) -> torch.Tensor | None:
    if attention_mask is None:
        return None
    return torch.cat(
        [
            attention_mask,
            torch.ones(
                (batch_size, gen_length),
                dtype=attention_mask.dtype,
                device=device,
            ),
        ],
        dim=-1,
    )


@torch.no_grad()
def forward_logits(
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
        attention_cat = (
            torch.cat([attention_mask, attention_mask], dim=0)
            if attention_mask is not None
            else None
        )
        logits = model(x_cat, attention_mask=attention_cat).logits
        logits, un_logits = torch.chunk(logits, 2, dim=0)
        return un_logits + (cfg_scale + 1.0) * (logits - un_logits)

    return model(x, attention_mask=attention_mask).logits


def apply_logits_masks(
    logits: torch.Tensor,
    *,
    logits_eos_inf: bool,
    mask_id: int,
    eos_id: int = 126081,
) -> torch.Tensor:
    masked_ids = [int(mask_id)]
    if logits_eos_inf:
        masked_ids.append(int(eos_id))

    valid_ids = [idx for idx in masked_ids if 0 <= idx < logits.shape[-1]]
    if valid_ids:
        logits = logits.clone()
        logits[:, :, valid_ids] = -torch.inf
    return logits


def sample_x0_from_logits(
    logits: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
    return torch.argmax(logits_with_noise, dim=-1)


@torch.no_grad()
def low_confidence_step(
    x: torch.Tensor,
    logits: torch.Tensor,
    *,
    prompt_len: int,
    block_idx: int,
    inner_step: int,
    block_length: int,
    num_transfer_tokens: torch.Tensor,
    temperature: float,
    remasking: str,
    mask_id: int,
    confidence_eos_eot_inf: bool,
    eos_id: int = 126081,
    eot_id: int = 126348,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One official LLaDA low-confidence transition.

    Returns ``(new_x, transfer_index, x0)``.  The position-set probability is
    intentionally not represented; this matches the low-confidence treatment in
    the SMC-DDM plan and paper Appendix C.3.
    """
    mask_index = x == mask_id
    block_end = prompt_len + (block_idx + 1) * block_length

    logits_for_sampling = logits
    logits_with_noise = add_gumbel_noise(logits_for_sampling, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1)

    logits_for_confidence = logits
    if confidence_eos_eot_inf:
        valid_ids = [
            idx for idx in (int(eos_id), int(eot_id)) if 0 <= idx < logits.shape[-1]
        ]
        if valid_ids:
            logits_for_confidence = logits_for_confidence.clone()
            logits_for_confidence[:, :, valid_ids] = -torch.inf

    if remasking == "low_confidence":
        probs = F.softmax(logits_for_confidence, dim=-1)
        x0_p = torch.gather(probs, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
    elif remasking == "random":
        x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
    else:
        raise NotImplementedError(f"Unsupported LLaDA remasking strategy: {remasking}")

    x0_p[:, block_end:] = -torch.inf
    x0 = torch.where(mask_index, x0, x)
    confidence = torch.where(mask_index, x0_p, -torch.inf)

    transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
    for j in range(confidence.shape[0]):
        k = int(num_transfer_tokens[j, inner_step].item())
        if k <= 0:
            continue
        _, select_index = torch.topk(confidence[j], k=k)
        transfer_index[j, select_index] = True

    new_x = x.clone()
    new_x[transfer_index] = x0[transfer_index]
    return new_x, transfer_index, x0
