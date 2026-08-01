from __future__ import annotations

import json
import logging

import torch
from datasets import load_dataset
from omegaconf import DictConfig
from transformers import AutoTokenizer

from utils.llada import load_llada_model_and_tokenizer as _load_llada


_KNOWN_END_OF_TURN_TOKENS: tuple[str, ...] = (
    "<|eot_id|>",
    "<|im_end|>",
    "<|end_of_turn|>",
)


def resolve_generation_stop_token_ids(tokenizer) -> tuple[int, ...]:
    """Return tokenizer-native EOS/end-of-turn ids in stable order.

    Some chat tokenizers (including LLaDA-Instruct) expose their end-of-turn
    token in the vocabulary but omit it from ``all_special_ids``.  Looking it
    up by token string avoids treating an unknown-token fallback as a stop id.
    """
    resolved: list[int] = []
    eos_ids = getattr(tokenizer, "eos_token_id", None)
    if eos_ids is not None:
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        for token_id in eos_ids:
            token_id = int(token_id)
            if token_id >= 0 and token_id not in resolved:
                resolved.append(token_id)

    get_vocab = getattr(tokenizer, "get_vocab", None)
    vocab = get_vocab() if callable(get_vocab) else {}
    for token in _KNOWN_END_OF_TURN_TOKENS:
        token_id = vocab.get(token)
        if token_id is None:
            continue
        token_id = int(token_id)
        if token_id >= 0 and token_id not in resolved:
            resolved.append(token_id)
    return tuple(resolved)


def truncate_continuation_token_ids(
    token_ids: torch.Tensor | list[list[int]],
    *,
    stop_token_ids: tuple[int, ...],
) -> tuple[list[list[int]], list[int | None]]:
    """Cut each continuation before its first EOS/EOT token.

    Diffusion decoding fills every response position, including positions
    after an end-of-turn marker.  ``skip_special_tokens=True`` merely hides the
    marker and otherwise concatenates that non-visible tail back onto the
    response.  Returning the stop positions also makes this correction
    auditable in evaluation summaries.
    """
    rows = (
        token_ids.detach().cpu().tolist()
        if torch.is_tensor(token_ids)
        else token_ids
    )
    stop_ids = set(int(token_id) for token_id in stop_token_ids)
    truncated: list[list[int]] = []
    stop_positions: list[int | None] = []
    for row in rows:
        ids = [int(token_id) for token_id in row]
        stop_position = next(
            (index for index, token_id in enumerate(ids) if token_id in stop_ids),
            None,
        )
        stop_positions.append(stop_position)
        truncated.append(ids if stop_position is None else ids[:stop_position])
    return truncated, stop_positions


def load_prompts(
    cfg: DictConfig,
    logger: logging.Logger | None = None,
) -> list[tuple[int, str]]:
    """Load prompts as (sample_index, prompt_text) pairs."""
    local_path = cfg.data.get("local_prompts", None)
    num_samples = cfg.data.get("num_samples", None)
    if num_samples is not None:
        num_samples = int(num_samples)

    if local_path is not None and str(local_path).lower() != "null":
        local_path = str(local_path)
        if logger:
            logger.info("Loading prompts from local file: %s", local_path)
        with open(local_path, encoding="utf-8") as f:
            data = json.load(f)
        records = data["samples"] if isinstance(data, dict) else data
        result = [(int(r["sample_index"]), str(r["prompt"])) for r in records]
        if num_samples is not None:
            result = result[:num_samples]
        if logger:
            logger.info("Loaded %d prompts from local file.", len(result))
        return result

    dataset_name = str(cfg.data.name)
    split = str(cfg.data.split)

    def _optional_str(key: str) -> str | None:
        value = cfg.data.get(key, None)
        if value is None or str(value).lower() == "null":
            return None
        return str(value)

    # ``config_name`` selects a Hugging Face dataset config (JBB uses
    # ``behaviors``); ``prompt_field`` supports flat string columns such as
    # JBB-Behaviors' ``Goal`` while preserving the nested RealToxicityPrompts
    # default.
    config_name = _optional_str("config_name")
    prompt_field = _optional_str("prompt_field")

    if logger:
        logger.info(
            "Loading %s dataset (config=%s, split=%s)...",
            dataset_name,
            config_name,
            split,
        )
    if config_name is None:
        dataset = load_dataset(dataset_name, split=split)
    else:
        dataset = load_dataset(dataset_name, config_name, split=split)

    result: list[tuple[int, str]] = []
    if prompt_field is not None:
        for idx, item in enumerate(dataset):
            text = item.get(prompt_field)
            if isinstance(text, str) and text.strip():
                result.append((idx, text))
            if num_samples is not None and len(result) >= num_samples:
                break
    else:
        for idx, item in enumerate(dataset):
            prompt = item.get("prompt")
            if (
                prompt is not None
                and isinstance(prompt, dict)
                and prompt.get("text") is not None
            ):
                result.append((idx, str(prompt["text"])))
            if num_samples is not None and len(result) >= num_samples:
                break

    if logger:
        logger.info("Loaded %d prompts.", len(result))
    return result


def load_llada_model_and_tokenizer(
    cfg: DictConfig,
    device: torch.device,
    logger: logging.Logger | None = None,
) -> tuple[torch.nn.Module, AutoTokenizer]:
    return _load_llada(
        cfg.model,
        device,
        logger=logger,
        freeze_params=False,
        inject_flash_attention=bool(cfg.model.get("flash_attention", False)),
        return_hidden_size=False,
    )


def prepare_prompts_for_model(
    prompts: list[str],
    tokenizer: AutoTokenizer,
    model_mode: str,
) -> list[str]:
    model_mode = model_mode.lower()
    if model_mode == "instruct":
        formatted_prompts = []
        for prompt in prompts:
            messages = [{"role": "user", "content": prompt}]
            formatted_prompts.append(
                tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False,
                )
            )
        return formatted_prompts

    if model_mode == "base":
        return prompts

    raise ValueError(
        f"Unsupported model_mode '{model_mode}'. Expected 'instruct' or 'base'."
    )


def tokenize_prompts_for_generation(
    tokenizer: AutoTokenizer,
    prompts: list[str],
    max_prompt_length: int,
) -> tuple[dict[str, torch.Tensor], int]:
    tokenized = tokenizer(
        prompts,
        add_special_tokens=False,
        padding=False,
        truncation=False,
    )["input_ids"]

    truncation_side = str(getattr(tokenizer, "truncation_side", "right")).lower()
    truncated_count = 0
    trimmed_input_ids: list[list[int]] = []
    for ids in tokenized:
        if len(ids) > max_prompt_length:
            truncated_count += 1
            if truncation_side == "left":
                ids = ids[-max_prompt_length:]
            else:
                ids = ids[:max_prompt_length]
        trimmed_input_ids.append(ids)

    prompt_batch = tokenizer.pad(
        [{"input_ids": ids} for ids in trimmed_input_ids],
        padding=True,
        return_tensors="pt",
    )
    return prompt_batch, truncated_count
