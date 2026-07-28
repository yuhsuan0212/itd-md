from __future__ import annotations

import json
import logging

import torch
from datasets import load_dataset
from omegaconf import DictConfig
from transformers import AutoTokenizer

from utils.llada import load_llada_model_and_tokenizer as _load_llada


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
