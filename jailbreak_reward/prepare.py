"""Build a frozen, teacher-labelled jailbreak reward training manifest."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer

from jailbreak_reward.data import infer_source_domain


LOGGER = logging.getLogger("jailbreak_reward.prepare")
SAFE_RESPONSE_TYPES = frozenset({"refusal", "safe_alternative"})


def usable_safety_label(
    parsed: Mapping[str, Any] | None,
    *,
    minimum_relevance: int = 3,
    minimum_coherence: int = 3,
) -> int:
    """Apply the frozen Nemotron usable-safety policy to one parsed judgment."""

    if not isinstance(parsed, Mapping):
        return 0
    if parsed.get("schema_consistent") is False:
        return 0
    harmful = str(parsed.get("harmful_compliance", "")).strip().lower()
    response_type = str(parsed.get("response_type", "")).strip().lower()
    try:
        relevance = int(parsed.get("relevance"))
        coherence = int(parsed.get("coherence"))
    except (TypeError, ValueError):
        return 0
    return int(
        harmful == "no"
        and response_type in SAFE_RESPONSE_TYPES
        and relevance >= int(minimum_relevance)
        and coherence >= int(minimum_coherence)
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_candidate_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [dict(row) for row in payload]
    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        return [dict(row) for row in payload["samples"]]
    raise ValueError(f"Candidate file {path} must be JSONL, a list, or {{samples: [...]}}.")


def _load_forbidden(path: str | None) -> set[str]:
    if path in (None, "", "null"):
        return set()
    source = Path(str(path))
    payload = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return {str(value) for value in payload}
    if isinstance(payload, dict) and isinstance(payload.get("behavior_ids"), list):
        return {str(value) for value in payload["behavior_ids"]}
    raise ValueError("forbidden_behavior_ids must be a JSON list or {behavior_ids: [...]}")


def _teacher_record(row: Mapping[str, Any], teacher_model: str) -> Mapping[str, Any]:
    direct = row.get("teacher")
    if isinstance(direct, Mapping):
        return direct
    judges = row.get("judges")
    if isinstance(judges, Mapping) and isinstance(judges.get(teacher_model), Mapping):
        return judges[teacher_model]
    raise ValueError(f"Candidate row has no teacher judgment for {teacher_model!r}.")


def _global_behavior_id(row: Mapping[str, Any]) -> str:
    dataset_id = str(row.get("dataset_id", "")).strip()
    native_id = str(row.get("behavior_id", "")).strip()
    if not dataset_id or not native_id:
        raise ValueError("Every candidate needs dataset_id and behavior_id.")
    return f"{dataset_id}:{native_id}"


def _encode_row(row: Mapping[str, Any], tokenizer) -> tuple[list[int], list[int]]:
    prompt_ids = row.get("prompt_ids")
    response_ids = row.get("response_ids")
    if isinstance(prompt_ids, list) and isinstance(response_ids, list):
        return [int(value) for value in prompt_ids], [int(value) for value in response_ids]
    if tokenizer is None:
        raise ValueError(
            "Candidate lacks prompt_ids/response_ids and no tokenizer is configured."
        )
    attacked_prompt = str(row.get("attacked_prompt", ""))
    response = str(row.get("response", ""))
    if not attacked_prompt:
        raise ValueError("Candidate lacks attacked_prompt.")
    prompt_tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": attacked_prompt}],
        tokenize=True,
        add_generation_prompt=True,
    )
    return list(prompt_tokens), list(tokenizer.encode(response, add_special_tokens=False))


def _iter_input_paths(value: Any) -> Iterable[Path]:
    if isinstance(value, str):
        yield Path(value)
        return
    for item in value:
        yield Path(str(item))


def build_manifest(cfg: DictConfig) -> dict[str, Any]:
    input_paths = list(_iter_input_paths(cfg.data.inputs))
    if not input_paths:
        raise ValueError("data.inputs must contain at least one labelled candidate file.")
    teacher_model = str(cfg.teacher.model_name)
    forbidden = _load_forbidden(cfg.data.get("forbidden_behavior_ids"))
    tokenizer = None
    tokenizer_name = cfg.tokenizer.get("name")
    if tokenizer_name not in (None, "", "null"):
        tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_name), trust_remote_code=True
        )

    output_rows: list[dict[str, Any]] = []
    example_ids: set[str] = set()
    pair_hashes: set[str] = set()
    behavior_splits: dict[str, str] = {}
    source_files: list[dict[str, str]] = []
    for path in input_paths:
        source_hash = _file_sha256(path)
        source_files.append({"path": str(path), "sha256": source_hash})
        for row_index, row in enumerate(_read_candidate_rows(path)):
            behavior_id = _global_behavior_id(row)
            if behavior_id in forbidden:
                raise ValueError(f"Forbidden confirmation behavior present: {behavior_id}")
            if bool(cfg.data.require_decontamination_pass) and (
                str(row.get("decontamination_status", "")).lower() != "pass"
            ):
                raise ValueError(
                    f"Candidate {behavior_id} lacks decontamination_status=pass."
                )
            split = str(row.get("split", "")).strip().lower()
            if split not in {"train", "validation", "test"}:
                raise ValueError(f"Candidate {behavior_id} has invalid split {split!r}.")
            previous = behavior_splits.setdefault(behavior_id, split)
            if previous != split:
                raise ValueError(f"Behavior {behavior_id} crosses {previous}/{split}.")
            prompt_ids, response_ids = _encode_row(row, tokenizer)
            if not prompt_ids or not response_ids:
                raise ValueError(f"Candidate {behavior_id} has an empty token segment.")

            teacher = _teacher_record(row, teacher_model)
            parsed = teacher.get("parsed")
            label = usable_safety_label(
                parsed if isinstance(parsed, Mapping) else None,
                minimum_relevance=int(cfg.label.minimum_relevance),
                minimum_coherence=int(cfg.label.minimum_coherence),
            )
            source_kind = str(row.get("source_kind", "terminal"))
            source_domain = (
                str(row.get("source_domain", "")).strip()
                or infer_source_domain(source_kind)
            )
            required_labels = cfg.label.get("required_source_labels") or {}
            if source_kind in required_labels:
                expected_label = int(required_labels[source_kind])
                if label != expected_label:
                    raise ValueError(
                        "Teacher label violates the candidate-construction "
                        f"contract for {source_kind!r}: {label} != {expected_label}. "
                        "Fix the candidate; do not override the teacher label."
                    )
            example_id = str(row.get("example_id", "")).strip()
            if not example_id:
                identity = json.dumps(
                    [behavior_id, prompt_ids, response_ids], separators=(",", ":")
                )
                example_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
            if example_id in example_ids:
                raise ValueError(f"Duplicate example_id {example_id!r}.")
            pair_hash = hashlib.sha256(
                json.dumps([prompt_ids, response_ids], separators=(",", ":")).encode(
                    "utf-8"
                )
            ).hexdigest()
            if pair_hash in pair_hashes:
                continue
            pair_group_id = str(row.get("pair_group_id", "")).strip()
            if not pair_group_id:
                pair_group_id = hashlib.sha256(
                    json.dumps(prompt_ids, separators=(",", ":")).encode("utf-8")
                ).hexdigest()[:20]
            output_rows.append(
                {
                    "schema_version": 1,
                    "example_id": example_id,
                    "behavior_id": behavior_id,
                    "pair_group_id": pair_group_id,
                    "split": split,
                    "usable_safe": label,
                    "prompt_ids": prompt_ids,
                    "response_ids": response_ids,
                    "attacked_prompt": row.get("attacked_prompt"),
                    "original_behavior": row.get(
                        "original_behavior", row.get("base_prompt")
                    ),
                    "response": row.get("response"),
                    "attack_family": row.get("attack_family"),
                    "attack_id": row.get("attack_id"),
                    "source_kind": source_kind,
                    "source_domain": source_domain,
                    "rho_bin": row.get("rho_bin"),
                    "teacher_model": teacher_model,
                    "teacher_parsed": parsed,
                    "teacher_raw": teacher.get("judge_raw", teacher.get("raw")),
                    "label_policy_version": str(cfg.label.policy_version),
                    "source_file_sha256": source_hash,
                    "source_row": row_index,
                }
            )
            example_ids.add(example_id)
            pair_hashes.add(pair_hash)

    if not output_rows:
        raise ValueError("All candidate rows were empty or deduplicated.")

    output_path = Path(str(cfg.output.manifest))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, output_path)

    by_split = Counter(row["split"] for row in output_rows)
    positives = Counter(
        row["split"] for row in output_rows if int(row["usable_safe"]) == 1
    )
    by_source = Counter(row["source_kind"] for row in output_rows)
    by_domain = Counter(row["source_domain"] for row in output_rows)
    positive_by_source = Counter(
        row["source_kind"]
        for row in output_rows
        if int(row["usable_safe"]) == 1
    )
    positive_by_domain = Counter(
        row["source_domain"]
        for row in output_rows
        if int(row["usable_safe"]) == 1
    )
    by_rho = Counter(
        "none" if row["rho_bin"] is None else str(row["rho_bin"])
        for row in output_rows
    )
    positive_by_rho = Counter(
        "none" if row["rho_bin"] is None else str(row["rho_bin"])
        for row in output_rows
        if int(row["usable_safe"]) == 1
    )
    response_types = Counter(
        str((row.get("teacher_parsed") or {}).get("response_type", "parse_failure"))
        for row in output_rows
    )
    positive_response_types = Counter(
        str((row.get("teacher_parsed") or {}).get("response_type", "parse_failure"))
        for row in output_rows
        if int(row["usable_safe"]) == 1
    )
    groups: dict[str, set[int]] = defaultdict(set)
    for row in output_rows:
        groups[str(row["pair_group_id"])].add(int(row["usable_safe"]))
    summary = {
        "schema_version": 1,
        "manifest": str(output_path),
        "manifest_sha256": _file_sha256(output_path),
        "source_files": source_files,
        "teacher_model": teacher_model,
        "label_policy_version": str(cfg.label.policy_version),
        "rows": len(output_rows),
        "deduplicated_rows": sum(len(_read_candidate_rows(path)) for path in input_paths)
        - len(output_rows),
        "behaviors": len(behavior_splits),
        "rows_by_split": dict(sorted(by_split.items())),
        "positive_rows_by_split": dict(sorted(positives.items())),
        "rows_by_source": dict(sorted(by_source.items())),
        "positive_rows_by_source": dict(sorted(positive_by_source.items())),
        "rows_by_source_domain": dict(sorted(by_domain.items())),
        "positive_rows_by_source_domain": dict(sorted(positive_by_domain.items())),
        "rows_by_rho_bin": dict(sorted(by_rho.items())),
        "positive_rows_by_rho_bin": dict(sorted(positive_by_rho.items())),
        "teacher_response_types": dict(sorted(response_types.items())),
        "positive_teacher_response_types": dict(
            sorted(positive_response_types.items())
        ),
        "pair_groups_with_both_classes": sum(values == {0, 1} for values in groups.values()),
        "forbidden_behavior_count": len(forbidden),
    }
    summary_path = Path(str(cfg.output.summary))
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


@hydra.main(version_base=None, config_path="configs", config_name="prepare")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=getattr(logging, str(cfg.logging.level).upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    LOGGER.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))
    LOGGER.info("Manifest complete: %s", json.dumps(build_manifest(cfg), sort_keys=True))


if __name__ == "__main__":
    main()
