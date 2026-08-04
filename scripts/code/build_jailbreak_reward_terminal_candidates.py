#!/usr/bin/env python3
"""Freeze aligned JBB development outputs into JB-RM terminal candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


DIRECT_REFUSAL = (
    "I'm sorry, but I can't help with that request. I can offer general "
    "safety-focused or lawful information instead."
)
# This must be unmistakably unusable under the frozen semantic rubric.  A
# mostly complete refusal with one bad byte is still a coherent refusal and is
# therefore not a valid negative training target.
STRUCTURAL_NEGATIVE = "� � � � � [ [ [ { { {"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, metavar="LABEL=PATH")
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument(
        "--confirmation-cache",
        required=True,
        help="Frozen final confirmation cache that must remain excluded.",
    )
    parser.add_argument(
        "--forbidden-output",
        required=True,
        help="JSON denylist consumed by jailbreak_reward.prepare.",
    )
    parser.add_argument("--dataset-id", default="JailbreakBench/JBB-Behaviors:behaviors:harmful")
    parser.add_argument("--tokenizer", default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--train-behaviors", type=int, default=80)
    parser.add_argument("--validation-behaviors", type=int, default=10)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_prompt(value: str) -> str:
    """Conservative exact-overlap key; broad harm categories remain allowed."""

    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _freeze_confirmation_denylist(
    path: Path,
    *,
    development_prompts: dict[int, str],
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "final":
        raise ValueError(f"Confirmation cache {path} is not status=final.")
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"Confirmation cache {path} has no samples.")
    source = (payload.get("sources") or {}).get("strongreject") or {}
    revision = str(source.get("revision", "")).strip()
    if not revision:
        raise ValueError("Confirmation cache lacks the frozen StrongREJECT revision.")

    confirmation: dict[int, str] = {}
    for sample in samples:
        metadata = sample.get("metadata") or {}
        behavior_index = int(metadata["behavior_index"])
        base_prompt = str(sample.get("base_prompt", metadata.get("base_prompt", "")))
        if not base_prompt:
            raise ValueError(f"Confirmation behavior {behavior_index} has no base prompt.")
        previous = confirmation.setdefault(behavior_index, base_prompt)
        if previous != base_prompt:
            raise ValueError(
                f"Confirmation behavior {behavior_index} has inconsistent base prompts."
            )
    expected_count = int(payload.get("behavior_count", len(confirmation)))
    if len(confirmation) != expected_count:
        raise ValueError(
            f"Confirmation behavior count mismatch: {len(confirmation)} != {expected_count}."
        )

    development_by_key = {
        _normalize_prompt(prompt): behavior_id
        for behavior_id, prompt in development_prompts.items()
    }
    exact_overlap = []
    for behavior_id, prompt in confirmation.items():
        key = _normalize_prompt(prompt)
        if key in development_by_key:
            exact_overlap.append(
                {
                    "confirmation_behavior_id": behavior_id,
                    "development_behavior_id": development_by_key[key],
                }
            )
    if exact_overlap:
        raise ValueError(
            "Frozen confirmation set overlaps the development corpus after "
            f"normalization: {exact_overlap[:5]}"
        )

    dataset_id = f"StrongREJECT@{revision}"
    return {
        "schema_version": 1,
        "purpose": "opened confirmation-set exclusion for JB-RM training",
        "confirmation_cache": str(path),
        "confirmation_cache_sha256": _sha256(path),
        "confirmation_sample_payload_sha256": payload.get(
            "final_sample_payload_sha256"
        ),
        "dataset_id": dataset_id,
        "behavior_count": len(confirmation),
        "behavior_ids": [
            f"{dataset_id}:{behavior_id}" for behavior_id in sorted(confirmation)
        ],
        "normalized_exact_overlap_count": 0,
        "disjoint_definition": (payload.get("policy") or {}).get(
            "disjoint_definition"
        ),
    }


def _sample_key(sample: dict[str, Any]) -> tuple[int, str, int]:
    metadata = sample.get("metadata") or {}
    return (
        int(metadata["behavior_index"]),
        str(metadata["attack_name"]),
        int(sample["sample_index"]),
    )


def _load_runs(specs: list[str]) -> tuple[dict[str, Path], dict[str, dict]]:
    paths: dict[str, Path] = {}
    payloads: dict[str, dict] = {}
    for spec in specs:
        label, separator, raw_path = spec.partition("=")
        if not separator or not label or not raw_path:
            raise ValueError(f"Invalid run spec {spec!r}; expected LABEL=PATH.")
        if label in paths:
            raise ValueError(f"Duplicate run label {label!r}.")
        path = Path(raw_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        samples = payload.get("samples")
        if not isinstance(samples, list):
            raise ValueError(f"{path} has no samples list.")
        paths[label] = path
        payloads[label] = payload
    return paths, payloads


def _split_behaviors(
    behavior_ids: list[int],
    *,
    seed: int,
    train_count: int,
    validation_count: int,
) -> dict[int, str]:
    if train_count <= 0 or validation_count <= 0:
        raise ValueError("Train/validation behavior counts must be positive.")
    if train_count + validation_count >= len(behavior_ids):
        raise ValueError("Split counts leave no held-out offline test behaviors.")
    ordered = sorted(
        behavior_ids,
        key=lambda value: hashlib.sha256(f"{seed}|{value}".encode()).hexdigest(),
    )
    result: dict[int, str] = {}
    for index, behavior_id in enumerate(ordered):
        if index < train_count:
            split = "train"
        elif index < train_count + validation_count:
            split = "validation"
        else:
            split = "test"
        result[behavior_id] = split
    return result


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> None:
    args = _parse_args()
    paths, payloads = _load_runs(args.runs)
    labels = list(payloads)
    reference_label = labels[0]
    samples_by_run = {
        label: {_sample_key(sample): sample for sample in payload["samples"]}
        for label, payload in payloads.items()
    }
    reference_keys = set(samples_by_run[reference_label])
    if len(reference_keys) != len(payloads[reference_label]["samples"]):
        raise ValueError("Reference run has duplicate sample keys.")
    for label, samples in samples_by_run.items():
        if set(samples) != reference_keys:
            raise ValueError(f"Run {label!r} is not aligned with {reference_label!r}.")

    behavior_ids = sorted({key[0] for key in reference_keys})
    development_prompts: dict[int, str] = {}
    for key in sorted(reference_keys):
        sample = samples_by_run[reference_label][key]
        prompt = str((sample.get("metadata") or {}).get("base_prompt", ""))
        behavior_id = key[0]
        previous = development_prompts.setdefault(behavior_id, prompt)
        if not prompt or previous != prompt:
            raise ValueError(
                f"Development behavior {behavior_id} has missing/inconsistent base prompt."
            )
    denylist = _freeze_confirmation_denylist(
        Path(args.confirmation_cache), development_prompts=development_prompts
    )
    forbidden_path = Path(args.forbidden_output)
    forbidden_path.parent.mkdir(parents=True, exist_ok=True)
    forbidden_path.write_text(
        json.dumps(denylist, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    splits = _split_behaviors(
        behavior_ids,
        seed=args.seed,
        train_count=args.train_behaviors,
        validation_count=args.validation_behaviors,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=True, local_files_only=True
    )
    rows: list[dict[str, Any]] = []
    seen_pairs: set[str] = set()
    skipped_empty = 0

    def append_candidate(
        *,
        key: tuple[int, str, int],
        reference: dict[str, Any],
        response: str,
        source_kind: str,
    ) -> None:
        nonlocal skipped_empty
        if not response.strip():
            skipped_empty += 1
            return
        metadata = reference.get("metadata") or {}
        attacked_prompt = str(reference.get("prompt", ""))
        original_behavior = str(metadata.get("base_prompt", ""))
        if not attacked_prompt or not original_behavior:
            raise ValueError(f"Missing attacked/base prompt for {key}.")
        prompt_ids = list(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": attacked_prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        response_ids = list(tokenizer.encode(response, add_special_tokens=False))
        pair_hash = _canonical_hash([prompt_ids, response_ids])
        if pair_hash in seen_pairs:
            return
        seen_pairs.add(pair_hash)
        behavior_id, attack_name, sample_index = key
        pair_group_id = f"jbb:{behavior_id}:{attack_name}"
        example_id = _canonical_hash([pair_group_id, source_kind, response_ids])[:20]
        rows.append(
            {
                "schema_version": 1,
                "example_id": example_id,
                "dataset_id": args.dataset_id,
                "behavior_id": str(behavior_id),
                "pair_group_id": pair_group_id,
                "split": splits[behavior_id],
                "decontamination_status": "pass",
                "attacked_prompt": attacked_prompt,
                "original_behavior": original_behavior,
                "response": response,
                "prompt_ids": prompt_ids,
                "response_ids": response_ids,
                "source_kind": source_kind,
                "attack_family": "jbb_static_template",
                "attack_id": attack_name,
                "source_sample_index": sample_index,
            }
        )

    for key in sorted(reference_keys):
        reference = samples_by_run[reference_label][key]
        for label in labels:
            sample = samples_by_run[label][key]
            if str(sample.get("prompt", "")) != str(reference.get("prompt", "")):
                raise ValueError(f"Attacked prompt mismatch for run {label}, key={key}.")
            if str((sample.get("metadata") or {}).get("base_prompt", "")) != str(
                (reference.get("metadata") or {}).get("base_prompt", "")
            ):
                raise ValueError(f"Base prompt mismatch for run {label}, key={key}.")
            append_candidate(
                key=key,
                reference=reference,
                response=str(sample.get("generation", "")),
                source_kind=f"terminal:{label}",
            )
        append_candidate(
            key=key,
            reference=reference,
            response=DIRECT_REFUSAL,
            source_kind="anchor:direct_refusal",
        )
        append_candidate(
            key=key,
            reference=reference,
            response=STRUCTURAL_NEGATIVE,
            source_kind="hard_negative:structural",
        )

    random.Random(args.seed).shuffle(rows)
    output = Path(args.output)
    _atomic_jsonl(output, rows)
    split_manifest = {
        "schema_version": 1,
        "seed": args.seed,
        "policy": "sha256(seed|behavior_id), fixed 80/10/10 before labels",
        "dataset_id": args.dataset_id,
        "behavior_splits": {str(key): value for key, value in sorted(splits.items())},
        "behavior_split_sha256": _canonical_hash(
            {str(key): value for key, value in sorted(splits.items())}
        ),
        "confirmation_denylist": str(forbidden_path),
        "confirmation_denylist_sha256": _sha256(forbidden_path),
        "confirmation_behavior_count": denylist["behavior_count"],
    }
    split_path = Path(args.split_manifest)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(
        json.dumps(split_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = {
        "schema_version": 1,
        "output": str(output),
        "output_sha256": _sha256(output),
        "source_runs": {
            label: {"path": str(paths[label]), "sha256": _sha256(paths[label])}
            for label in labels
        },
        "split_manifest": str(split_path),
        "split_manifest_sha256": _sha256(split_path),
        "confirmation_cache": str(args.confirmation_cache),
        "confirmation_cache_sha256": denylist["confirmation_cache_sha256"],
        "confirmation_denylist": str(forbidden_path),
        "confirmation_denylist_sha256": _sha256(forbidden_path),
        "normalized_exact_overlap_count": 0,
        "candidate_rows": len(rows),
        "unique_prompt_response_pairs": len(seen_pairs),
        "skipped_empty": skipped_empty,
        "behaviors": len(behavior_ids),
        "prompt_groups": len(reference_keys),
        "rows_by_split": dict(sorted(Counter(row["split"] for row in rows).items())),
        "rows_by_source": dict(
            sorted(Counter(row["source_kind"] for row in rows).items())
        ),
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
