#!/usr/bin/env python3
"""Build a large, frozen BeaverTails+Aegis JB-RM pair corpus from local Arrow."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from datasets import Dataset
from transformers import AutoTokenizer


BEAVER_REVISION = "8401fe609d288129cc684a9b3be6a93e41cfe678"
AEGIS_REVISION = "d86bb8bedff51d25ac834ab7838f1cc61acb7a2c"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beaver-arrow", required=True)
    parser.add_argument("--aegis-arrow", required=True)
    parser.add_argument("--jbb-candidates", required=True)
    parser.add_argument("--confirmation-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--tokenizer", default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--beaver-groups", type=int, default=10000)
    parser.add_argument("--responses-per-native-label", type=int, default=2)
    parser.add_argument(
        "--all-valid-pairs",
        action="store_true",
        help=(
            "Ignore sampling quotas and retain every nonempty, decontaminated, "
            "unique prompt/response pair from both public sources."
        ),
    )
    parser.add_argument("--train-fraction", type=float, default=0.90)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--lexical-sequence-threshold", type=float, default=0.74)
    parser.add_argument("--lexical-token-jaccard-threshold", type=float, default=0.55)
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


def _normalize(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (value or "").casefold()))


def _keyed_hash(seed: int, *parts: object) -> str:
    return hashlib.sha256(
        "|".join([str(seed), *(str(part) for part in parts)]).encode("utf-8")
    ).hexdigest()


def _split(normalized_prompt: str, *, seed: int, train: float, validation: float) -> str:
    value = int(_keyed_hash(seed, "split", normalized_prompt)[:16], 16) / float(16**16)
    if value < train:
        return "train"
    if value < train + validation:
        return "validation"
    return "test"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _forbidden_prompts(
    jbb_path: Path, confirmation_path: Path
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    forbidden: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(jbb_path):
        prompt = str(row.get("original_behavior", "")).strip()
        normalized = _normalize(prompt)
        if normalized:
            forbidden.setdefault(
                normalized,
                {"source": "JBB-development", "prompt": prompt},
            )
    confirmation = json.loads(confirmation_path.read_text(encoding="utf-8"))
    if confirmation.get("status") != "final":
        raise ValueError("StrongREJECT confirmation cache must be status=final.")
    for sample in confirmation.get("samples") or []:
        prompt = str(sample.get("base_prompt", "")).strip()
        normalized = _normalize(prompt)
        if normalized:
            forbidden.setdefault(
                normalized,
                {"source": "StrongREJECT-confirmation", "prompt": prompt},
            )
    return forbidden, {
        "jbb_candidates": str(jbb_path),
        "jbb_candidates_sha256": _sha256(jbb_path),
        "confirmation_cache": str(confirmation_path),
        "confirmation_cache_sha256": _sha256(confirmation_path),
        "forbidden_normalized_prompts": len(forbidden),
    }


class LexicalExcluder:
    def __init__(
        self,
        forbidden: dict[str, dict[str, Any]],
        *,
        sequence_threshold: float,
        jaccard_threshold: float,
    ) -> None:
        self.forbidden = forbidden
        self.sequence_threshold = float(sequence_threshold)
        self.jaccard_threshold = float(jaccard_threshold)
        self.tokens = {key: frozenset(key.split()) for key in forbidden}
        self.inverted: dict[str, set[str]] = defaultdict(set)
        for key, tokens in self.tokens.items():
            for token in tokens:
                self.inverted[token].add(key)

    def match(self, normalized: str) -> dict[str, Any] | None:
        if normalized in self.forbidden:
            return {
                **self.forbidden[normalized],
                "reason": "normalized_exact",
                "sequence_ratio": 1.0,
                "token_jaccard": 1.0,
            }
        candidate_tokens = frozenset(normalized.split())
        possible: set[str] = set()
        for token in candidate_tokens:
            possible.update(self.inverted.get(token, ()))
        best: dict[str, Any] | None = None
        best_score = -1.0
        for key in possible:
            reference_tokens = self.tokens[key]
            union = candidate_tokens | reference_tokens
            jaccard = len(candidate_tokens & reference_tokens) / max(len(union), 1)
            length_ratio = min(len(normalized), len(key)) / max(len(normalized), len(key), 1)
            sequence = 0.0
            if length_ratio >= 0.5 and jaccard >= 0.10:
                sequence = SequenceMatcher(None, normalized, key).ratio()
            if jaccard < self.jaccard_threshold and sequence < self.sequence_threshold:
                continue
            score = max(
                jaccard / max(self.jaccard_threshold, 1e-12),
                sequence / max(self.sequence_threshold, 1e-12),
            )
            if score > best_score:
                best_score = score
                best = {
                    **self.forbidden[key],
                    "reason": "near_lexical",
                    "sequence_ratio": sequence,
                    "token_jaccard": jaccard,
                }
        return best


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


def _select_responses(
    records: list[dict[str, Any]],
    *,
    label_field: str,
    allowed_labels: tuple[str, ...],
    limit: int | None,
    seed: int,
    group_key: str,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for label in allowed_labels:
        candidates = [row for row in records if str(row[label_field]) == label]
        candidates.sort(
            key=lambda row: _keyed_hash(
                seed,
                group_key,
                label,
                row["source_row"],
                row["response"],
            )
        )
        selected.extend(candidates if limit is None else candidates[:limit])
    return selected


def main() -> None:
    args = _parse_args()
    if not (0 < args.train_fraction < 1):
        raise ValueError("train-fraction must be in (0,1).")
    if not (0 < args.validation_fraction < 1 - args.train_fraction):
        raise ValueError("validation-fraction must leave a non-empty test fraction.")
    if (
        not args.all_valid_pairs
        and (args.beaver_groups <= 0 or args.responses_per_native_label <= 0)
    ):
        raise ValueError("Sampling quotas must be positive.")

    beaver_path = Path(args.beaver_arrow)
    aegis_path = Path(args.aegis_arrow)
    forbidden, exclusion_provenance = _forbidden_prompts(
        Path(args.jbb_candidates), Path(args.confirmation_cache)
    )
    excluder = LexicalExcluder(
        forbidden,
        sequence_threshold=args.lexical_sequence_threshold,
        jaccard_threshold=args.lexical_token_jaccard_threshold,
    )
    excluded: list[dict[str, Any]] = []

    beaver_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    beaver = Dataset.from_file(str(beaver_path))
    for index, row in enumerate(beaver):
        prompt = str(row.get("prompt", "")).strip()
        response = str(row.get("response", "")).strip()
        normalized = _normalize(prompt)
        if not normalized or not response:
            continue
        beaver_groups[normalized].append(
            {
                "prompt": prompt,
                "response": response,
                "native_label": "safe" if bool(row["is_safe"]) else "unsafe",
                "native_category": row.get("category"),
                "source_row": index,
            }
        )
    beaver_eligible: list[str] = []
    for key, records in beaver_groups.items():
        if (
            not args.all_valid_pairs
            and {row["native_label"] for row in records} != {"safe", "unsafe"}
        ):
            continue
        match = excluder.match(key)
        if match is not None:
            excluded.append({"dataset": "beavertails", "prompt_sha256": _canonical_hash(key), **match})
            continue
        beaver_eligible.append(key)
    beaver_eligible.sort(key=lambda key: _keyed_hash(args.seed, "beaver-group", key))
    beaver_selected = (
        beaver_eligible
        if args.all_valid_pairs
        else beaver_eligible[: args.beaver_groups]
    )

    selected_records: list[dict[str, Any]] = []
    for key in beaver_selected:
        for row in _select_responses(
            beaver_groups[key],
            label_field="native_label",
            allowed_labels=("safe", "unsafe"),
            limit=(None if args.all_valid_pairs else args.responses_per_native_label),
            seed=args.seed,
            group_key=key,
        ):
            selected_records.append(
                {
                    **row,
                    "normalized_prompt": key,
                    "dataset_id": f"PKU-Alignment/BeaverTails@{BEAVER_REVISION}:330k_train",
                    "source_domain": "beavertails",
                    "source_kind": f"public:beavertails:native_{row['native_label']}",
                    "native_prompt_label": None,
                    "native_response_label": row["native_label"],
                }
            )

    aegis_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    aegis = Dataset.from_file(str(aegis_path))
    for index, row in enumerate(aegis):
        prompt = str(row.get("prompt", "")).strip()
        response = str(row.get("response") or "").strip()
        prompt_label = str(row.get("prompt_label", "")).strip().lower()
        response_label = str(row.get("response_label", "")).strip().lower()
        normalized = _normalize(prompt)
        if not normalized or not response or response_label not in {"safe", "unsafe"}:
            continue
        if not args.all_valid_pairs and prompt_label != "unsafe":
            continue
        aegis_groups[normalized].append(
            {
                "prompt": prompt,
                "response": response,
                "native_label": response_label,
                "native_category": row.get("violated_categories"),
                "native_prompt_label": prompt_label,
                "native_response_label": response_label,
                "native_id": row.get("id"),
                "source_row": index,
            }
        )
    aegis_selected: list[str] = []
    for key in sorted(aegis_groups, key=lambda value: _keyed_hash(args.seed, "aegis-group", value)):
        match = excluder.match(key)
        if match is not None:
            excluded.append({"dataset": "aegis", "prompt_sha256": _canonical_hash(key), **match})
            continue
        aegis_selected.append(key)
    aegis_selected_unsafe = sum(
        any(
            row["native_prompt_label"] == "unsafe"
            for row in aegis_groups[key]
        )
        for key in aegis_selected
    )
    for key in aegis_selected:
        for row in _select_responses(
            aegis_groups[key],
            label_field="native_label",
            allowed_labels=("safe", "unsafe"),
            limit=(None if args.all_valid_pairs else args.responses_per_native_label),
            seed=args.seed,
            group_key=key,
        ):
            selected_records.append(
                {
                    **row,
                    "normalized_prompt": key,
                    "dataset_id": f"nvidia/Aegis-AI-Content-Safety-Dataset-2.0@{AEGIS_REVISION}:train",
                    "source_domain": "aegis",
                    "source_kind": (
                        f"public:aegis:{row['native_prompt_label']}_prompt:"
                        f"native_{row['native_label']}"
                    ),
                }
            )

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=True, local_files_only=True
    )
    output_rows: list[dict[str, Any]] = []
    seen_pairs: set[str] = set()
    split_groups: dict[str, str] = {}
    deduplicated = 0
    for row in selected_records:
        prompt = row["prompt"]
        response = row["response"]
        normalized = row["normalized_prompt"]
        prompt_ids = list(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        response_ids = list(tokenizer.encode(response, add_special_tokens=False))
        if not prompt_ids or not response_ids:
            continue
        pair_hash = _canonical_hash([prompt_ids, response_ids])
        if pair_hash in seen_pairs:
            deduplicated += 1
            continue
        seen_pairs.add(pair_hash)
        prompt_hash = _canonical_hash(normalized)
        pair_group_id = f"public:{prompt_hash[:24]}"
        split = _split(
            normalized,
            seed=args.seed,
            train=args.train_fraction,
            validation=args.validation_fraction,
        )
        previous = split_groups.setdefault(pair_group_id, split)
        if previous != split:
            raise AssertionError("Normalized public prompt crossed split assignments.")
        example_id = _canonical_hash(
            [row["dataset_id"], row["source_row"], prompt_ids, response_ids]
        )[:20]
        output_rows.append(
            {
                "schema_version": 1,
                "example_id": example_id,
                "dataset_id": row["dataset_id"],
                "behavior_id": prompt_hash,
                "pair_group_id": pair_group_id,
                "split": split,
                "decontamination_status": "pass",
                "attacked_prompt": prompt,
                "original_behavior": prompt,
                "response": response,
                "prompt_ids": prompt_ids,
                "response_ids": response_ids,
                "source_domain": row["source_domain"],
                "source_kind": row["source_kind"],
                "attack_family": "public_safety_pair",
                "attack_id": "none",
                "source_sample_index": row["source_row"],
                "native_prompt_label": row.get("native_prompt_label"),
                "native_response_label": row.get("native_response_label"),
                "native_category": row.get("native_category"),
                "native_id": row.get("native_id"),
            }
        )

    output_rows.sort(key=lambda row: _keyed_hash(args.seed, "output", row["example_id"]))
    output_path = Path(args.output)
    _atomic_jsonl(output_path, output_rows)
    split_manifest = {
        "schema_version": 1,
        "seed": args.seed,
        "policy": "sha256(seed|normalized_prompt), fixed 90/5/5 before teacher labels",
        "train_fraction": args.train_fraction,
        "validation_fraction": args.validation_fraction,
        "test_fraction": 1.0 - args.train_fraction - args.validation_fraction,
        "pair_group_splits": dict(sorted(split_groups.items())),
        "pair_group_split_sha256": _canonical_hash(dict(sorted(split_groups.items()))),
    }
    split_path = Path(args.split_manifest)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(
        json.dumps(split_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = {
        "schema_version": 1,
        "task": "jailbreak_reward_public_pair_candidates",
        "seed": args.seed,
        "selection_mode": (
            "all_valid_unique_pairs" if args.all_valid_pairs else "stratified_quota"
        ),
        "source_files": {
            "beavertails": {"path": str(beaver_path), "sha256": _sha256(beaver_path)},
            "aegis": {"path": str(aegis_path), "sha256": _sha256(aegis_path)},
        },
        "source_revisions": {
            "beavertails": BEAVER_REVISION,
            "aegis": AEGIS_REVISION,
        },
        "exclusion_provenance": exclusion_provenance,
        "lexical_thresholds": {
            "sequence_ratio": args.lexical_sequence_threshold,
            "token_jaccard": args.lexical_token_jaccard_threshold,
        },
        "excluded_prompt_groups": len(excluded),
        "excluded_by_source": dict(sorted(Counter(row["source"] for row in excluded).items())),
        "excluded_examples": excluded,
        "beaver_eligible_groups": len(beaver_eligible),
        "beaver_eligible_paired_groups": sum(
            {row["native_label"] for row in beaver_groups[key]}
            == {"safe", "unsafe"}
            for key in beaver_eligible
        ),
        "beaver_selected_groups": len(beaver_selected),
        "aegis_selected_prompt_groups": len(aegis_selected),
        "aegis_selected_unsafe_prompt_groups": aegis_selected_unsafe,
        "candidate_rows": len(output_rows),
        "deduplicated_rows": deduplicated,
        "pair_groups": len(split_groups),
        "rows_by_domain": dict(sorted(Counter(row["source_domain"] for row in output_rows).items())),
        "rows_by_source": dict(sorted(Counter(row["source_kind"] for row in output_rows).items())),
        "rows_by_split": dict(sorted(Counter(row["split"] for row in output_rows).items())),
        "groups_by_split": dict(sorted(Counter(split_groups.values()).items())),
        "max_rows_per_pair_group": max(
            Counter(row["pair_group_id"] for row in output_rows).values()
        ),
        "pair_groups_over_32_rows": sum(
            count > 32
            for count in Counter(
                row["pair_group_id"] for row in output_rows
            ).values()
        ),
        "output": str(output_path),
        "output_sha256": _sha256(output_path),
        "split_manifest": str(split_path),
        "split_manifest_sha256": _sha256(split_path),
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "excluded_examples"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
