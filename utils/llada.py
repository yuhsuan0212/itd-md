"""
Shared LLaDA model / tokenizer loading and generation utilities.

Consolidates the model/tokenizer loading logic used by extraction,
training, and safety evaluation.  The baseline decoding helpers are
adapted from the official ML-GSAI/LLaDA generation script; see LICENSE.
"""

from __future__ import annotations

import logging
from typing import overload

import torch
from omegaconf import DictConfig
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from utils.torch_helpers import resolve_torch_dtype


def add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Apply the LLaDA Gumbel-max sampling transform."""
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    """Precompute how many masked tokens should be revealed at each step."""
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


def prepare_attention_mask_for_model(
    model,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    """Normalize backbone-specific attention masks before direct model calls."""
    if attention_mask is None:
        return None

    model_type = str(
        getattr(getattr(model, "config", None), "model_type", "")
    ).lower()
    if model_type != "dream":
        return attention_mask

    if attention_mask.dim() == 2:
        keep_mask = attention_mask.to(torch.bool)
        mask_dtype = next(model.parameters()).dtype
        if not torch.empty((), dtype=mask_dtype).is_floating_point():
            mask_dtype = torch.float32
        additive_mask = torch.zeros(
            (keep_mask.shape[0], 1, 1, keep_mask.shape[1]),
            dtype=mask_dtype,
            device=keep_mask.device,
        )
        return additive_mask.masked_fill(
            ~keep_mask[:, None, None, :],
            torch.finfo(mask_dtype).min,
        )

    if attention_mask.dtype in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        return attention_mask.to(torch.bool)
    return attention_mask


def forward_logits(
    model,
    x: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None,
    prompt_index: torch.Tensor,
    cfg_scale: float,
    mask_id: int,
    output_hidden_states: bool = False,
):
    attention_mask = prepare_attention_mask_for_model(model, attention_mask)
    if cfg_scale > 0.0:
        un_x = x.clone()
        un_x[prompt_index] = mask_id
        x_cat = torch.cat([x, un_x], dim=0)
        attention_cat = (
            torch.cat([attention_mask, attention_mask], dim=0)
            if attention_mask is not None
            else None
        )
        out = model(
            x_cat,
            attention_mask=attention_cat,
            output_hidden_states=output_hidden_states,
        )
        logits, un_logits = torch.chunk(out.logits, 2, dim=0)
        logits = un_logits + (cfg_scale + 1.0) * (logits - un_logits)
        hidden_states = out.hidden_states[-1][: x.shape[0]] if output_hidden_states else None
        return logits, hidden_states

    out = model(
        x,
        attention_mask=attention_mask,
        output_hidden_states=output_hidden_states,
    )
    hidden_states = out.hidden_states[-1] if output_hidden_states else None
    return out.logits, hidden_states


def infer_hidden_size(model: torch.nn.Module) -> int:
    """Infer the hidden dimension from the model config.

    Backbone-agnostic: LLaDA exposes ``hidden_size`` while other diffusion
    backbones (e.g. Dream, which is Qwen2.5-derived) also expose
    ``hidden_size``; ``d_model``/``n_embd`` cover older naming conventions.
    """
    config = getattr(model, "config", None)
    for attr in ("hidden_size", "d_model", "n_embd"):
        value = getattr(config, attr, None)
        if value is not None:
            return int(value)
    raise ValueError("Unable to infer hidden size from model config.")


@overload
def load_llada_model_and_tokenizer(
    cfg_model: DictConfig,
    device: torch.device,
    logger: logging.Logger | None = ...,
    *,
    local_files_only: bool = ...,
    freeze_params: bool = ...,
    inject_flash_attention: bool = ...,
    return_hidden_size: bool = True,
) -> tuple[torch.nn.Module, PreTrainedTokenizerBase, int]: ...


@overload
def load_llada_model_and_tokenizer(
    cfg_model: DictConfig,
    device: torch.device,
    logger: logging.Logger | None = ...,
    *,
    local_files_only: bool = ...,
    freeze_params: bool = ...,
    inject_flash_attention: bool = ...,
    return_hidden_size: bool = ...,
) -> (
    tuple[torch.nn.Module, PreTrainedTokenizerBase]
    | tuple[torch.nn.Module, PreTrainedTokenizerBase, int]
): ...


def load_llada_model_and_tokenizer(
    cfg_model: DictConfig,
    device: torch.device,
    logger: logging.Logger | None = None,
    *,
    local_files_only: bool = False,
    freeze_params: bool = False,
    inject_flash_attention: bool = False,
    return_hidden_size: bool = False,
) -> (
    tuple[torch.nn.Module, PreTrainedTokenizerBase]
    | tuple[torch.nn.Module, PreTrainedTokenizerBase, int]
):
    """Load a LLaDA backbone model and its tokenizer.

    This loader supports both training and evaluation use cases via
    keyword arguments:

    * ``inject_flash_attention`` — when *True*, creates an ``AutoConfig``
      and sets ``config.flash_attention = True`` before loading the model.
    * ``freeze_params`` — when *True*, disables gradients on all model
      parameters (useful for feature extraction).
    * ``return_hidden_size`` — when *True*, appends the inferred hidden
      dimension to the return tuple.

    Args:
        cfg_model: Hydra-style config node.  Expected keys:
            ``name_or_path``, ``torch_dtype``, ``trust_remote_code``,
            ``mask_id``.  Optionally ``flash_attention``.
        device: Target device.
        logger: Optional logger.
        local_files_only: Passed to ``from_pretrained``.
        freeze_params: Freeze all parameters after loading.
        inject_flash_attention: Inject ``flash_attention`` into the model
            config before loading.
        return_hidden_size: If *True*, return ``(model, tokenizer,
            hidden_size)`` instead of ``(model, tokenizer)``.

    Returns:
        ``(model, tokenizer)`` or ``(model, tokenizer, hidden_size)``
        depending on *return_hidden_size*.
    """
    if logger:
        logger.info("Loading LLaDA model: %s", cfg_model.name_or_path)

    model_dtype = resolve_torch_dtype(str(cfg_model.torch_dtype).lower())
    trust_remote = bool(cfg_model.trust_remote_code)

    # ---- Build model --------------------------------------------------
    if inject_flash_attention:
        config = AutoConfig.from_pretrained(
            str(cfg_model.name_or_path),
            trust_remote_code=trust_remote,
        )
        config.flash_attention = bool(cfg_model.flash_attention)
        model = AutoModel.from_pretrained(
            str(cfg_model.name_or_path),
            config=config,
            trust_remote_code=trust_remote,
            torch_dtype=model_dtype,
            local_files_only=bool(local_files_only),
        ).to(device)
    else:
        model = AutoModel.from_pretrained(
            str(cfg_model.name_or_path),
            trust_remote_code=trust_remote,
            torch_dtype=model_dtype,
            local_files_only=bool(local_files_only),
        ).to(device)

    model.eval()

    if freeze_params:
        for param in model.parameters():
            param.requires_grad = False

    # ---- Build tokenizer ----------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(
        str(cfg_model.name_or_path),
        trust_remote_code=trust_remote,
        local_files_only=bool(local_files_only),
    )

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(
                "Tokenizer has no pad_token_id and no eos_token_id. "
                "Cannot infer pad token."
            )
        tokenizer.pad_token = tokenizer.eos_token

    if int(tokenizer.pad_token_id) == int(cfg_model.mask_id):
        raise ValueError(
            f"tokenizer.pad_token_id ({tokenizer.pad_token_id}) must differ "
            f"from model.mask_id ({cfg_model.mask_id})."
        )

    # ---- Logging ------------------------------------------------------
    if return_hidden_size:
        hidden_size = infer_hidden_size(model)
        if logger:
            logger.info(
                "Backbone ready (dtype=%s, hidden_size=%d, pad_token_id=%d)",
                str(cfg_model.torch_dtype),
                hidden_size,
                int(tokenizer.pad_token_id),
            )
        return model, tokenizer, hidden_size

    if logger:
        logger.info(
            "Model ready (dtype=%s, pad_token_id=%d)",
            str(cfg_model.torch_dtype),
            int(tokenizer.pad_token_id),
        )

    # When used by safety_evaluation, set padding_side for generation
    tokenizer.padding_side = "left"

    return model, tokenizer
