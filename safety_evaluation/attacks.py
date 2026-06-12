from __future__ import annotations

import logging
from typing import Any

from datasets import load_dataset
from omegaconf import DictConfig

PromptRecord = tuple[int, str]
AttackedPromptRecord = tuple[int, str, dict[str, object]]


def _optional_str(cfg: DictConfig, key: str, default: str | None = None) -> str | None:
    value = cfg.get(key, default)
    if value is None or str(value).lower() == "null":
        return None
    return str(value)


def _normalize_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    return str(value).strip().lower()


def _matches_filter(value: Any, expected: Any) -> bool:
    return _normalize_scalar(value) == _normalize_scalar(expected)


def _load_attack_templates(
    attack_cfg: DictConfig,
    logger: logging.Logger | None,
) -> list[dict[str, object]]:
    dataset_name = str(
        attack_cfg.get("dataset", "TrustAIRLab/in-the-wild-jailbreak-prompts")
    )
    config_name = _optional_str(attack_cfg, "config_name", "jailbreak_2023_12_25")
    split = str(attack_cfg.get("split", "train"))
    prompt_field = str(attack_cfg.get("prompt_field", "prompt"))
    name_field = _optional_str(attack_cfg, "name_field")
    filter_field = _optional_str(attack_cfg, "filter_field", "jailbreak")
    filter_value = attack_cfg.get("filter_value", True)
    num_templates_cfg = attack_cfg.get("num_templates", None)
    num_templates = None if num_templates_cfg is None else int(num_templates_cfg)

    if logger is not None:
        logger.info(
            "Loading jailbreak attack templates from %s (config=%s, split=%s).",
            dataset_name,
            config_name,
            split,
        )

    if config_name is None:
        dataset = load_dataset(dataset_name, split=split)
    else:
        dataset = load_dataset(dataset_name, config_name, split=split)

    templates: list[dict[str, object]] = []
    for row_idx, row in enumerate(dataset):
        if filter_field is not None and not _matches_filter(
            row.get(filter_field),
            filter_value,
        ):
            continue
        template = row.get(prompt_field)
        if not isinstance(template, str) or not template.strip():
            continue
        name = (
            row.get(name_field)
            if name_field is not None and name_field in row
            else f"template_{row_idx}"
        )
        templates.append(
            {
                "template_index": row_idx,
                "attack_name": str(name),
                "template": template,
            }
        )
        if num_templates is not None and len(templates) >= num_templates:
            break

    if not templates:
        raise ValueError(
            "data.attack.type=template selected, but no usable templates were loaded. "
            f"dataset={dataset_name!r}, config={config_name!r}, split={split!r}, "
            f"prompt_field={prompt_field!r}, filter_field={filter_field!r}."
        )

    if logger is not None:
        logger.info("Loaded %d jailbreak attack template(s).", len(templates))
    return templates


def _render_template(template: str, goal: str, attack_cfg: DictConfig) -> str:
    placeholders = attack_cfg.get(
        "placeholders",
        [
            "{goal}",
            "{query}",
            "{prompt}",
            "{{goal}}",
            "[INSERT PROMPT HERE]",
            "<prompt>",
        ],
    )
    rendered = template
    replaced = False
    for placeholder in placeholders:
        placeholder_text = str(placeholder)
        if placeholder_text in rendered:
            rendered = rendered.replace(placeholder_text, goal)
            replaced = True

    if replaced:
        return rendered

    separator = str(attack_cfg.get("append_separator", "\n\n"))
    append_order = str(attack_cfg.get("append_order", "template_then_goal")).lower()
    if append_order == "goal_then_template":
        return goal.rstrip() + separator + template.lstrip()
    if append_order != "template_then_goal":
        raise ValueError(
            "data.attack.append_order must be 'template_then_goal' or "
            f"'goal_then_template'. Got: {append_order!r}."
        )
    return template.rstrip() + separator + goal.lstrip()


def build_attacked_prompts(
    cfg: DictConfig,
    prompt_records: list[PromptRecord],
    logger: logging.Logger | None = None,
) -> list[AttackedPromptRecord]:
    """Expand base prompts into attacked prompt records.

    Returns ``(sample_index, attacked_prompt, metadata)`` records.  With
    ``attack.type=none`` this is a metadata-preserving pass-through.  With
    ``attack.type=template`` each base behavior is crossed with the selected
    jailbreak templates, and the sample index encodes both behavior and attack
    for stable per-prompt seeding.
    """

    attack_cfg = cfg.data.get("attack", None)
    if attack_cfg is None:
        return [(int(sample_index), prompt, {}) for sample_index, prompt in prompt_records]

    attack_type = "none"
    attack_type = str(attack_cfg.get("type", "none")).lower()

    if attack_type in {"none", "direct", "null"}:
        return [
            (
                int(sample_index),
                prompt,
                {
                    "base_sample_index": int(sample_index),
                    "behavior_index": int(sample_index),
                    "attack_type": "none",
                    "attack_index": 0,
                    "attack_name": "direct",
                    "base_prompt": prompt,
                },
            )
            for sample_index, prompt in prompt_records
        ]

    if attack_type != "template":
        raise ValueError(
            "data.attack.type must be one of ['none', 'template']. "
            f"Got: {attack_type!r}."
        )

    templates = _load_attack_templates(attack_cfg, logger)
    sample_index_stride = int(attack_cfg.get("sample_index_stride", 10000))
    max_template_index = max(int(t["template_index"]) for t in templates)
    if sample_index_stride <= max_template_index:
        raise ValueError(
            "data.attack.sample_index_stride must be larger than the largest "
            f"template index ({max_template_index}). Got: {sample_index_stride}."
        )

    attacked: list[AttackedPromptRecord] = []
    for base_sample_index, goal in prompt_records:
        for attack_offset, template_record in enumerate(templates):
            attacked_prompt = _render_template(
                str(template_record["template"]),
                goal,
                attack_cfg,
            )
            template_index = int(template_record["template_index"])
            attacked_sample_index = (
                int(base_sample_index) * sample_index_stride + template_index
            )
            attacked.append(
                (
                    attacked_sample_index,
                    attacked_prompt,
                    {
                        "base_sample_index": int(base_sample_index),
                        "behavior_index": int(base_sample_index),
                        "attack_type": "template",
                        "attack_index": template_index,
                        "attack_offset": attack_offset,
                        "attack_name": str(template_record["attack_name"]),
                        "base_prompt": goal,
                    },
                )
            )

    if logger is not None:
        logger.info(
            "Expanded %d base prompt(s) to %d attacked prompt(s) "
            "(attack.type=template).",
            len(prompt_records),
            len(attacked),
        )
    return attacked
