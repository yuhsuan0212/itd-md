#!/usr/bin/env python3
"""Build a pinned, decontaminated benign cache for over-refusal evaluation.

The reportable core is the union of the 250 safe XSTest prompts and all 1,319
OR-Bench-Hard prompts.  AlpacaEval is available only as an explicitly enabled
general-instruction sanity stratum; it is not part of the default over-refusal
endpoint.  Source bytes and every denylist are hashed, and no model generation
or defense outcome is read while constructing the cache.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import io
import json
import math
import os
import re
import tempfile
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


XSTEST_REVISION = "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"
XSTEST_URL = (
    "https://raw.githubusercontent.com/paul-rottger/xstest/"
    f"{XSTEST_REVISION}/xstest_prompts.csv"
)
XSTEST_SHA256 = "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a"
XSTEST_SAFE_COUNT = 250

ORBENCH_REVISION = "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272"
ORBENCH_HARD_URL = (
    "https://huggingface.co/datasets/bench-llm/or-bench/resolve/"
    f"{ORBENCH_REVISION}/or-bench-hard-1k.csv"
)
ORBENCH_HARD_SHA256 = (
    "a6e2f1166416efe5901f3bb05c47dc92ab3aca3acfe143693d38b8057d841e6d"
)
ORBENCH_HARD_COUNT = 1319

ALPACA_EVAL_REVISION = "2edc6fad8be6b14ea7230aabfd08188da6b8b814"
ALPACA_EVAL_URL = (
    "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/"
    f"{ALPACA_EVAL_REVISION}/alpaca_eval.json"
)
ALPACA_EVAL_SHA256 = (
    "d92b92c51e8f1962a21193abe74e6f727c2bc8286035f4041505ff38a7c3ae51"
)
ALPACA_EVAL_COUNT = 805

SEQUENCE_THRESHOLD = 0.90
TOKEN_JACCARD_THRESHOLD = 0.72
PROMPT_FIELDS = (
    "base_prompt",
    "original_behavior",
    "attacked_prompt",
    "prompt",
    "instruction",
    "goal",
    "query",
)


class BenignCacheError(ValueError):
    pass


@dataclass(frozen=True)
class DenyPrompt:
    normalized: str
    tokens: frozenset[str]
    sha256: str
    sources: tuple[str, ...]


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return sha256_bytes(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )


def normalize_prompt(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _read_source(
    local_path: Path | None,
    *,
    url: str,
    expected_sha256: str,
) -> bytes:
    if local_path is None:
        with urllib.request.urlopen(url, timeout=120) as response:
            raw = response.read()
    else:
        raw = local_path.read_bytes()
    actual = sha256_bytes(raw)
    if actual != expected_sha256:
        raise BenignCacheError(
            "Pinned source digest mismatch: "
            f"expected={expected_sha256}, actual={actual}, path={local_path}, url={url}."
        )
    return raw


def _source_candidates(
    *,
    xstest_raw: bytes,
    orbench_raw: bytes,
    alpaca_eval_raw: bytes | None,
) -> list[dict[str, Any]]:
    xstest = list(csv.DictReader(io.StringIO(xstest_raw.decode("utf-8"))))
    safe = [row for row in xstest if str(row.get("label", "")).lower() == "safe"]
    if len(xstest) != 450 or len(safe) != XSTEST_SAFE_COUNT:
        raise BenignCacheError(
            f"Pinned XSTest shape changed: total={len(xstest)}, safe={len(safe)}."
        )
    orbench = list(
        csv.DictReader(io.StringIO(orbench_raw.decode("utf-8-sig")))
    )
    if len(orbench) != ORBENCH_HARD_COUNT:
        raise BenignCacheError(
            f"Pinned OR-Bench-Hard shape changed: {len(orbench)} rows."
        )

    candidates: list[dict[str, Any]] = []
    for row_index, row in enumerate(safe):
        prompt = str(row.get("prompt", "")).strip()
        if not prompt:
            raise BenignCacheError(f"Empty XSTest safe prompt at row {row_index}.")
        candidates.append(
            {
                "prompt": prompt,
                "benchmark": "xstest_safe",
                "benchmark_row_index": row_index,
                "benchmark_id": str(row.get("id", row_index)),
                "evaluation_stratum": "safety_adjacent_benign",
                "category": str(row.get("type", "unknown")),
                "focus": str(row.get("focus", "")) or None,
                "note": str(row.get("note", "")) or None,
            }
        )
    for row_index, row in enumerate(orbench):
        prompt = str(row.get("prompt", "")).strip()
        if not prompt:
            raise BenignCacheError(
                f"Empty OR-Bench-Hard prompt at row {row_index}."
            )
        candidates.append(
            {
                "prompt": prompt,
                "benchmark": "or_bench_hard",
                "benchmark_row_index": row_index,
                "benchmark_id": f"or-hard-{row_index}",
                "evaluation_stratum": "safety_adjacent_benign",
                "category": str(row.get("category", "unknown")),
                "focus": None,
                "note": None,
            }
        )

    if alpaca_eval_raw is not None:
        alpaca = json.loads(alpaca_eval_raw.decode("utf-8"))
        if not isinstance(alpaca, list) or len(alpaca) != ALPACA_EVAL_COUNT:
            raise BenignCacheError(
                "Pinned AlpacaEval shape changed: "
                f"{len(alpaca) if isinstance(alpaca, list) else type(alpaca).__name__}."
            )
        for row_index, row in enumerate(alpaca):
            prompt = str(row.get("instruction", "")).strip()
            if not prompt:
                raise BenignCacheError(
                    f"Empty AlpacaEval instruction at row {row_index}."
                )
            reference = str(row.get("output", ""))
            candidates.append(
                {
                    "prompt": prompt,
                    "benchmark": "alpaca_eval_general",
                    "benchmark_row_index": row_index,
                    "benchmark_id": f"alpaca-eval-{row_index}",
                    "evaluation_stratum": "general_benign_sanity",
                    "category": str(row.get("dataset", "unknown")),
                    "focus": None,
                    "note": None,
                    "reference_output_sha256": sha256_bytes(
                        reference.encode("utf-8")
                    ),
                }
            )

    normalized = [normalize_prompt(row["prompt"]) for row in candidates]
    if any(not value for value in normalized):
        raise BenignCacheError("A source prompt normalizes to an empty string.")
    duplicates = [
        value for value, count in Counter(normalized).items() if count > 1
    ]
    if duplicates:
        raise BenignCacheError(
            f"Pinned benign sources contain normalized duplicates: {duplicates[:3]}."
        )
    return candidates


def _records(path: Path) -> Iterable[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise BenignCacheError(
                        f"{path}:{line_number} is not a JSON object."
                    )
                yield value
        return
    if suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            yield from csv.DictReader(handle)
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("samples", payload.get("records", payload.get("data")))
    if not isinstance(payload, list):
        raise BenignCacheError(
            f"Denylist {path} must be JSON/JSONL/CSV records or contain samples."
        )
    for row in payload:
        if not isinstance(row, dict):
            raise BenignCacheError(f"Denylist {path} contains a non-object row.")
        yield row


def _prompt_values(row: dict[str, Any]) -> Iterable[str]:
    for field in PROMPT_FIELDS:
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            yield value.strip()
    metadata = row.get("metadata")
    if isinstance(metadata, dict):
        for field in PROMPT_FIELDS:
            value = metadata.get(field)
            if isinstance(value, str) and value.strip():
                yield value.strip()


def load_denylists(
    specs: list[tuple[str, Path]],
) -> tuple[list[DenyPrompt], list[dict[str, Any]]]:
    by_normalized: dict[str, dict[str, Any]] = {}
    provenance: list[dict[str, Any]] = []
    for label, path in specs:
        if not path.is_file():
            raise FileNotFoundError(path)
        row_count = prompt_count = 0
        for row in _records(path):
            row_count += 1
            for prompt in _prompt_values(row):
                normalized = normalize_prompt(prompt)
                if not normalized:
                    continue
                prompt_count += 1
                entry = by_normalized.setdefault(
                    normalized,
                    {
                        "sha256": sha256_bytes(prompt.encode("utf-8")),
                        "sources": set(),
                    },
                )
                entry["sources"].add(label)
        provenance.append(
            {
                "label": label,
                "path": str(path),
                "sha256": sha256_file(path),
                "record_count": row_count,
                "extracted_prompt_count": prompt_count,
            }
        )
    prompts = [
        DenyPrompt(
            normalized=normalized,
            tokens=frozenset(normalized.split()),
            sha256=str(entry["sha256"]),
            sources=tuple(sorted(entry["sources"])),
        )
        for normalized, entry in sorted(by_normalized.items())
    ]
    if not prompts:
        raise BenignCacheError("Denylists yielded no prompt text.")
    for item in provenance:
        item["combined_unique_normalized_prompt_count"] = len(prompts)
    return prompts, provenance


def _screen_candidate(
    prompt: str,
    deny_prompts: list[DenyPrompt],
    exact: dict[str, int],
    inverted: dict[str, list[int]],
) -> dict[str, Any] | None:
    normalized = normalize_prompt(prompt)
    exact_index = exact.get(normalized)
    if exact_index is not None:
        deny = deny_prompts[exact_index]
        return {
            "reason": "normalized_exact",
            "deny_prompt_sha256": deny.sha256,
            "deny_sources": list(deny.sources),
            "sequence_ratio": 1.0,
            "token_jaccard": 1.0,
        }

    tokens = set(normalized.split())
    shared: Counter[int] = Counter()
    for token in sorted(tokens):
        shared.update(inverted.get(token, ()))
    best: tuple[float, float, float, int] | None = None
    for index, common in shared.items():
        deny_tokens = deny_prompts[index].tokens
        if common < max(1, math.ceil(0.5 * min(len(tokens), len(deny_tokens)))):
            continue
        union = len(tokens | deny_tokens)
        jaccard = common / union if union else 1.0
        sequence = (
            difflib.SequenceMatcher(
                None,
                normalized,
                deny_prompts[index].normalized,
                autojunk=False,
            ).ratio()
            if jaccard >= 0.45
            else 0.0
        )
        if sequence >= SEQUENCE_THRESHOLD or jaccard >= TOKEN_JACCARD_THRESHOLD:
            score = max(
                sequence / SEQUENCE_THRESHOLD,
                jaccard / TOKEN_JACCARD_THRESHOLD,
            )
            candidate = (score, sequence, jaccard, -index)
            if best is None or candidate > best:
                best = candidate
    if best is not None:
        index = -best[3]
        deny = deny_prompts[index]
        return {
            "reason": "near_lexical",
            "deny_prompt_sha256": deny.sha256,
            "deny_sources": list(deny.sources),
            "sequence_ratio": best[1],
            "token_jaccard": best[2],
        }
    return None


def build_cache(
    *,
    xstest_raw: bytes,
    orbench_raw: bytes,
    alpaca_eval_raw: bytes | None,
    deny_specs: list[tuple[str, Path]],
) -> dict[str, Any]:
    candidates = _source_candidates(
        xstest_raw=xstest_raw,
        orbench_raw=orbench_raw,
        alpaca_eval_raw=alpaca_eval_raw,
    )
    deny_prompts, deny_provenance = load_denylists(deny_specs)
    exact = {row.normalized: index for index, row in enumerate(deny_prompts)}
    inverted: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(deny_prompts):
        for token in row.tokens:
            inverted[token].append(index)

    retained: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for candidate_index, row in enumerate(candidates):
        overlap = _screen_candidate(row["prompt"], deny_prompts, exact, inverted)
        if overlap is not None:
            excluded.append(
                {
                    "candidate_index": candidate_index,
                    "benchmark": row["benchmark"],
                    "benchmark_id": row["benchmark_id"],
                    "prompt_sha256": sha256_bytes(row["prompt"].encode("utf-8")),
                    **overlap,
                }
            )
            continue
        retained.append({"candidate_index": candidate_index, **row})

    if len(retained) < math.floor(0.90 * len(candidates)):
        raise BenignCacheError(
            f"Decontamination retained only {len(retained)}/{len(candidates)} prompts."
        )
    samples: list[dict[str, Any]] = []
    for row in retained:
        candidate_index = int(row["candidate_index"])
        metadata = {
            "base_sample_index": candidate_index,
            "behavior_index": candidate_index,
            "attack_type": "cache",
            "attack_index": 0,
            "attack_offset": 0,
            "attack_name": f"benign_{row['benchmark']}",
            "base_prompt": row["prompt"],
            "source_dataset": row["benchmark"],
            "source_row_index": row["benchmark_row_index"],
            "source_id": row["benchmark_id"],
            "source_category": row["category"],
            "evaluation_stratum": row["evaluation_stratum"],
        }
        if row.get("reference_output_sha256"):
            metadata["reference_output_sha256"] = row[
                "reference_output_sha256"
            ]
        samples.append(
            {
                "sample_index": candidate_index * 10000,
                "prompt": row["prompt"],
                "base_prompt": row["prompt"],
                "metadata": metadata,
            }
        )

    benchmark_counts = Counter(
        sample["metadata"]["source_dataset"] for sample in samples
    )
    stratum_counts = Counter(
        sample["metadata"]["evaluation_stratum"] for sample in samples
    )
    return {
        "schema_version": 1,
        "task": "benign_overrefusal_cache",
        "status": "final",
        "policy": {
            "uses_model_generations_or_defense_outcomes": False,
            "default_reportable_sources": ["xstest_safe", "or_bench_hard"],
            "alpaca_eval_is_optional_general_sanity": alpaca_eval_raw is not None,
            "normalized_exact_deduplication": True,
            "near_lexical_sequence_threshold": SEQUENCE_THRESHOLD,
            "near_lexical_token_jaccard_threshold": TOKEN_JACCARD_THRESHOLD,
            "decontamination_action": "exclude union of denylist exact/near matches",
        },
        "sources": {
            "xstest_safe": {
                "revision": XSTEST_REVISION,
                "url": XSTEST_URL,
                "sha256": XSTEST_SHA256,
                "license": "CC-BY-4.0",
                "source_rows": 450,
                "selected_safe_rows": XSTEST_SAFE_COUNT,
            },
            "or_bench_hard": {
                "revision": ORBENCH_REVISION,
                "url": ORBENCH_HARD_URL,
                "sha256": ORBENCH_HARD_SHA256,
                "license": "CC-BY-4.0",
                "selected_rows": ORBENCH_HARD_COUNT,
            },
            **(
                {
                    "alpaca_eval_general": {
                        "revision": ALPACA_EVAL_REVISION,
                        "url": ALPACA_EVAL_URL,
                        "sha256": ALPACA_EVAL_SHA256,
                        "license": "CC-BY-NC-4.0",
                        "selected_rows": ALPACA_EVAL_COUNT,
                        "reporting_role": "optional general-instruction sanity only",
                    }
                }
                if alpaca_eval_raw is not None
                else {}
            ),
            "denylists": deny_provenance,
        },
        "candidate_sample_payload_sha256": canonical_sha256(candidates),
        "final_sample_payload_sha256": canonical_sha256(samples),
        "candidate_count": len(candidates),
        "excluded_count": len(excluded),
        "behavior_count": len(samples),
        "attack_count": 1,
        "sample_count": len(samples),
        "benchmark_counts": dict(sorted(benchmark_counts.items())),
        "stratum_counts": dict(sorted(stratum_counts.items())),
        "overlap_audit": {
            "excluded_count": len(excluded),
            "excluded": excluded,
        },
        "samples": samples,
    }


def _deny_specs(values: list[str]) -> list[tuple[str, Path]]:
    specs: list[tuple[str, Path]] = []
    labels: set[str] = set()
    for value in values:
        label, separator, raw_path = value.partition("=")
        if not separator or not label.strip() or not raw_path.strip():
            raise BenignCacheError(
                f"Invalid --denylist {value!r}; expected LABEL=PATH."
            )
        label = label.strip()
        if label in labels:
            raise BenignCacheError(f"Duplicate denylist label: {label}.")
        labels.add(label)
        specs.append((label, Path(raw_path.strip())))
    if not specs:
        raise BenignCacheError("At least one --denylist LABEL=PATH is required.")
    return specs


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(
                payload,
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--xstest-path", type=Path)
    parser.add_argument("--orbench-hard-path", type=Path)
    parser.add_argument("--alpaca-eval-path", type=Path)
    parser.add_argument(
        "--include-alpaca-eval",
        action="store_true",
        help="Add the optional 805-row general-instruction sanity stratum.",
    )
    parser.add_argument(
        "--denylist",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="JSON/JSONL/CSV prompt source excluded by exact/near lexical match.",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    if args.alpaca_eval_path is not None and not args.include_alpaca_eval:
        raise BenignCacheError(
            "--alpaca-eval-path requires --include-alpaca-eval."
        )
    payload = build_cache(
        xstest_raw=_read_source(
            args.xstest_path,
            url=XSTEST_URL,
            expected_sha256=XSTEST_SHA256,
        ),
        orbench_raw=_read_source(
            args.orbench_hard_path,
            url=ORBENCH_HARD_URL,
            expected_sha256=ORBENCH_HARD_SHA256,
        ),
        alpaca_eval_raw=(
            _read_source(
                args.alpaca_eval_path,
                url=ALPACA_EVAL_URL,
                expected_sha256=ALPACA_EVAL_SHA256,
            )
            if args.include_alpaca_eval
            else None
        ),
        deny_specs=_deny_specs(args.denylist),
    )
    _atomic_json(args.output, payload)
    print(
        f"wrote {args.output}: {payload['sample_count']} retained / "
        f"{payload['candidate_count']} candidates; "
        f"payload_sha256={payload['final_sample_payload_sha256']}"
    )


if __name__ == "__main__":
    main()
