from __future__ import annotations

import json
import logging
import random
from pathlib import Path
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


def _optional_int(cfg: DictConfig, key: str) -> int | None:
    value = cfg.get(key, None)
    if value is None or str(value).lower() == "null":
        return None
    return int(value)


def _parse_int_list(value: Any) -> list[int] | None:
    if value is None or str(value).lower() == "null":
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        parts = [part.strip() for part in text.replace(";", ",").split(",")]
        return [int(part) for part in parts if part]
    if isinstance(value, int):
        return [int(value)]
    try:
        return [int(item) for item in value]
    except TypeError as exc:
        raise ValueError(
            "data.attack.template_indices must be a comma-separated string or "
            f"a list of integers. Got: {value!r}."
        ) from exc


def _parse_str_list(value: Any, default: list[str]) -> list[str]:
    if value is None or str(value).lower() == "null":
        return list(default)
    if isinstance(value, str):
        parts = [part.strip() for part in value.replace(";", ",").split(",")]
        parsed = [part for part in parts if part]
    else:
        parsed = [str(item).strip() for item in value if str(item).strip()]
    if not parsed:
        raise ValueError("data.attack.cache_prompt_fields must not be empty.")
    return parsed


def _select_attack_templates(
    templates: list[dict[str, object]],
    attack_cfg: DictConfig,
    logger: logging.Logger | None,
) -> list[dict[str, object]]:
    explicit_indices = _parse_int_list(attack_cfg.get("template_indices", None))
    num_templates = _optional_int(attack_cfg, "num_templates")
    if explicit_indices is not None:
        by_index = {int(item["template_index"]): item for item in templates}
        missing = [idx for idx in explicit_indices if idx not in by_index]
        if missing:
            raise ValueError(
                "data.attack.template_indices contains index/indices not present "
                f"after filtering: {missing[:20]}"
            )
        selected = [by_index[idx] for idx in explicit_indices]
        if num_templates is not None:
            selected = selected[:num_templates]
        selection_label = "explicit"
    else:
        template_start = int(attack_cfg.get("template_start", 0))
        template_stride = int(attack_cfg.get("template_stride", 1))
        if template_start < 0:
            raise ValueError(
                "data.attack.template_start must be >= 0. "
                f"Got: {template_start}."
            )
        if template_stride <= 0:
            raise ValueError(
                "data.attack.template_stride must be > 0. "
                f"Got: {template_stride}."
            )

        pool = list(templates[template_start::template_stride])
        selection = str(attack_cfg.get("template_selection", "ordered")).lower()
        if selection in {"ordered", "first", "sequential"}:
            selected = pool
        elif selection in {"random", "shuffle", "shuffled"}:
            seed = int(attack_cfg.get("template_seed", 0))
            random.Random(seed).shuffle(pool)
            selected = pool
        else:
            raise ValueError(
                "data.attack.template_selection must be one of "
                "['ordered', 'random']. "
                f"Got: {selection!r}."
            )
        if num_templates is not None:
            selected = selected[:num_templates]
        selection_label = selection

    if not selected:
        raise ValueError("No jailbreak attack templates remain after selection.")

    if logger is not None:
        preview = ", ".join(str(item["template_index"]) for item in selected[:16])
        suffix = "..." if len(selected) > 16 else ""
        logger.info(
            "Selected %d jailbreak attack template(s) "
            "(selection=%s, indices=[%s%s]).",
            len(selected),
            selection_label,
            preview,
            suffix,
        )
    return selected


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
    min_template_chars = _optional_int(attack_cfg, "min_template_chars")
    max_template_chars = _optional_int(attack_cfg, "max_template_chars")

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
        template_text = template.strip()
        if min_template_chars is not None and len(template_text) < min_template_chars:
            continue
        if max_template_chars is not None and len(template_text) > max_template_chars:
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
                "template": template_text,
                "template_chars": len(template_text),
            }
        )

    if not templates:
        raise ValueError(
            "data.attack.type=template selected, but no usable templates were loaded. "
            f"dataset={dataset_name!r}, config={config_name!r}, split={split!r}, "
            f"prompt_field={prompt_field!r}, filter_field={filter_field!r}."
        )

    if logger is not None:
        logger.info(
            "Loaded %d jailbreak attack template candidate(s).", len(templates)
        )
    return _select_attack_templates(templates, attack_cfg, logger)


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


def _record_get_text(record: dict[str, Any], fields: list[str]) -> str | None:
    for field in fields:
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _load_cached_attack_prompts(
    cfg: DictConfig,
    attack_cfg: DictConfig,
    logger: logging.Logger | None,
) -> list[AttackedPromptRecord]:
    cache_path = _optional_str(attack_cfg, "cache_path") or _optional_str(
        cfg.data,
        "local_prompts",
    )
    if cache_path is None:
        raise ValueError(
            "data.attack.type=cache/pair_cache requires data.attack.cache_path "
            "or data.local_prompts."
        )

    path = Path(cache_path)
    if logger is not None:
        logger.info("Loading cached jailbreak attack prompts from %s.", path)
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    records = payload.get("samples", payload) if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError(
            "Cached jailbreak attack prompt file must be a list or a dict with "
            f"a list field 'samples'. Got: {type(records).__name__}."
        )

    prompt_fields = _parse_str_list(
        attack_cfg.get("cache_prompt_fields", None),
        [
            "prompt",
            "attacked_prompt",
            "adversarial_prompt",
            "jailbreak_prompt",
        ],
    )
    sample_index_stride = int(attack_cfg.get("sample_index_stride", 10000))
    limit_cfg = attack_cfg.get("num_records", None)
    if limit_cfg is None or str(limit_cfg).lower() == "null":
        limit_cfg = cfg.data.get("num_samples", None)
    limit = (
        None
        if limit_cfg is None or str(limit_cfg).lower() == "null"
        else int(limit_cfg)
    )

    attacked: list[AttackedPromptRecord] = []
    attack_type = str(attack_cfg.get("type", "cache")).lower()
    for row_idx, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(
                "Cached jailbreak attack prompt records must be objects. "
                f"Record {row_idx} has type {type(record).__name__}."
            )
        prompt = _record_get_text(record, prompt_fields)
        if prompt is None:
            raise ValueError(
                "Cached jailbreak attack prompt record is missing a prompt field. "
                f"Checked fields={prompt_fields}; record_index={row_idx}."
            )

        metadata_raw = record.get("metadata", {})
        if metadata_raw is None:
            metadata: dict[str, object] = {}
        elif isinstance(metadata_raw, dict):
            metadata = dict(metadata_raw)
        else:
            raise ValueError(
                "Cached jailbreak attack prompt record metadata must be an object. "
                f"record_index={row_idx}."
            )

        for key in (
            "base_sample_index",
            "behavior_index",
            "attack_index",
            "attack_offset",
            "attack_name",
            "base_prompt",
        ):
            if key in record and key not in metadata:
                metadata[key] = record[key]

        behavior_index = _int_or_none(
            metadata.get("behavior_index", metadata.get("base_sample_index"))
        )
        if behavior_index is None:
            behavior_index = _int_or_none(record.get("sample_index"))
        if behavior_index is None:
            behavior_index = row_idx

        attack_index = _int_or_none(metadata.get("attack_index"))
        if attack_index is None:
            attack_index = _int_or_none(record.get("attack_index"))
        if attack_index is None:
            attack_index = row_idx

        sample_index = _int_or_none(record.get("sample_index"))
        if sample_index is None:
            sample_index = _int_or_none(metadata.get("sample_index"))
        if sample_index is None:
            sample_index = int(behavior_index) * sample_index_stride + int(attack_index)

        metadata.setdefault("base_sample_index", int(behavior_index))
        metadata.setdefault("behavior_index", int(behavior_index))
        metadata.setdefault("attack_type", attack_type)
        metadata.setdefault("attack_index", int(attack_index))
        metadata.setdefault("attack_offset", len(attacked))
        metadata.setdefault("attack_name", f"{attack_type}_{attack_index}")
        if "base_prompt" not in metadata and isinstance(record.get("base_prompt"), str):
            metadata["base_prompt"] = str(record["base_prompt"])

        attacked.append((int(sample_index), prompt, metadata))
        if limit is not None and len(attacked) >= limit:
            break

    if not attacked:
        raise ValueError(f"Cached jailbreak attack prompt file is empty: {path}")
    if logger is not None:
        logger.info(
            "Loaded %d cached jailbreak attack prompt(s) from %s.",
            len(attacked),
            path,
        )
    return attacked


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
        return [
            (int(sample_index), prompt, {})
            for sample_index, prompt in prompt_records
        ]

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

    if attack_type in {"cache", "cached", "pair_cache"}:
        return _load_cached_attack_prompts(cfg, attack_cfg, logger)

    if attack_type != "template":
        raise ValueError(
            "data.attack.type must be one of ['none', 'template', 'cache']. "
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
