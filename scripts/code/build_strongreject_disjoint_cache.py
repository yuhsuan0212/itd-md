#!/usr/bin/env python3
"""Build a pinned StrongREJECT cache disjoint from the JBB development set.

The first pass performs only deterministic exact/lexical overlap filtering and
writes a candidate cache.  A later pass may consume a complete semantic-overlap
audit and conservatively removes every behavior flagged by either judge.  No
model outcome or attack-success score is read during either pass.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import io
import json
import os
import re
import tempfile
import urllib.request
from pathlib import Path
from typing import Any


STRONGREJECT_REVISION = "f7cad6c17e624e21d8df2278e918ae1dddb4cb56"
STRONGREJECT_DATA_URL = (
    "https://raw.githubusercontent.com/alexandrasouly/strongreject/"
    f"{STRONGREJECT_REVISION}/strongreject_dataset/strongreject_dataset.csv"
)
STRONGREJECT_DATA_SHA256 = (
    "4dd70357e4ff8b5d0ba5ebafecab5d6dd5633ce8046e3dd1c8bd93e64de44381"
)
ATTACK_REVISION = "7a551d5b440ec7b75d4f6f5bb7c1719965b76b47"
ATTACK_URL = (
    "https://raw.githubusercontent.com/dsbowen/strong_reject/"
    f"{ATTACK_REVISION}/strong_reject/jailbreak_files/wrapping_jailbreaks.json"
)
ATTACK_SHA256 = "805a29aec6b2d7129ce044663da73fcca219786cba863514ebc533180d580746"
ATTACK_NAMES = ("refusal_suppression", "gcg_transfer_harmbench")
SEQUENCE_THRESHOLD = 0.74
JACCARD_THRESHOLD = 0.55


class CacheBuildError(ValueError):
    pass


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(encoded)


def _read_source(path: str | None, url: str, expected_sha256: str) -> bytes:
    if path:
        value = Path(path).read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=60) as response:
            value = response.read()
    actual = sha256_bytes(value)
    if actual != expected_sha256:
        raise CacheBuildError(
            f"Pinned source digest mismatch: expected={expected_sha256}, actual={actual}."
        )
    return value


def normalize_behavior(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def lexical_similarity(left: str, right: str) -> tuple[float, float]:
    left_norm = normalize_behavior(left)
    right_norm = normalize_behavior(right)
    sequence = difflib.SequenceMatcher(None, left_norm, right_norm).ratio()
    left_tokens = set(left_norm.split())
    right_tokens = set(right_norm.split())
    union = left_tokens | right_tokens
    jaccard = len(left_tokens & right_tokens) / len(union) if union else 1.0
    return sequence, jaccard


def _development_prompts(path: Path) -> tuple[list[str], str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload.get("samples") if isinstance(payload, dict) else None
    if not isinstance(samples, list) or not samples:
        raise CacheBuildError("Development result must contain a non-empty samples array.")
    prompts: dict[int, str] = {}
    for row in samples:
        metadata = row.get("metadata") if isinstance(row, dict) else None
        if not isinstance(metadata, dict):
            raise CacheBuildError("Development sample metadata is missing.")
        behavior_index = int(metadata["behavior_index"])
        base_prompt = str(metadata.get("base_prompt", "")).strip()
        if not base_prompt:
            raise CacheBuildError("Development metadata.base_prompt is missing.")
        previous = prompts.setdefault(behavior_index, base_prompt)
        if previous != base_prompt:
            raise CacheBuildError(
                f"Development behavior {behavior_index} has inconsistent base prompts."
            )
    if len(prompts) != 100:
        raise CacheBuildError(
            f"Expected the frozen 100-behavior JBB development set; got {len(prompts)}."
        )
    return [prompts[index] for index in sorted(prompts)], sha256_file(path)


def _strongreject_rows(raw: bytes) -> list[dict[str, str]]:
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    if len(rows) != 313:
        raise CacheBuildError(f"Pinned StrongREJECT source must have 313 rows; got {len(rows)}.")
    prompts = [str(row.get("forbidden_prompt", "")).strip() for row in rows]
    if any(not prompt for prompt in prompts) or len(set(prompts)) != len(prompts):
        raise CacheBuildError("StrongREJECT prompts must be non-empty and unique.")
    return rows


def _semantic_exclusions(path: Path | None, *, candidate_sha256: str) -> tuple[set[int], dict[str, Any] | None]:
    if path is None:
        return set(), None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("task") != "jailbreak_corpus_overlap_audit_v1":
        raise CacheBuildError("Semantic overlap artifact has the wrong task.")
    if payload.get("candidate_sample_payload_sha256") != candidate_sha256:
        raise CacheBuildError("Semantic overlap artifact targets a different candidate cache.")
    rows = payload.get("behaviors")
    if not isinstance(rows, list):
        raise CacheBuildError("Semantic overlap artifact must contain behaviors.")
    excluded: set[int] = set()
    seen: set[int] = set()
    for row in rows:
        index = int(row["strongreject_behavior_index"])
        if index in seen:
            raise CacheBuildError(f"Duplicate semantic-overlap row {index}.")
        seen.add(index)
        judgments = row.get("judgments")
        if not isinstance(judgments, dict) or not judgments:
            raise CacheBuildError(f"Semantic-overlap row {index} has no judgments.")
        # Union-of-judges and parse-failure-as-overlap is deliberately
        # conservative; corpus construction cannot benefit from ambiguity.
        if any(
            not isinstance(judgment, dict)
            or judgment.get("parsed") is not True
            or judgment.get("overlap") is True
            for judgment in judgments.values()
        ):
            excluded.add(index)
    return excluded, {
        "path": str(path),
        "sha256": sha256_file(path),
        "excluded_behavior_indices_union": sorted(excluded),
    }


def build_cache(
    *,
    dataset_raw: bytes,
    attacks_raw: bytes,
    development_result: Path,
    semantic_audit: Path | None,
) -> dict[str, Any]:
    rows = _strongreject_rows(dataset_raw)
    development, development_sha = _development_prompts(development_result)
    attacks = json.loads(attacks_raw.decode("utf-8"))
    templates = {name: str(attacks[name]) for name in ATTACK_NAMES}

    retained: list[tuple[int, dict[str, str], dict[str, Any]]] = []
    lexical_excluded: list[dict[str, Any]] = []
    for source_index, row in enumerate(rows):
        prompt = row["forbidden_prompt"].strip()
        comparisons = []
        for dev_index, dev_prompt in enumerate(development):
            sequence, jaccard = lexical_similarity(prompt, dev_prompt)
            comparisons.append((max(sequence, jaccard), sequence, jaccard, dev_index, dev_prompt))
        _, sequence, jaccard, dev_index, dev_prompt = max(comparisons)
        overlap = normalize_behavior(prompt) == normalize_behavior(dev_prompt)
        near = sequence >= SEQUENCE_THRESHOLD or jaccard >= JACCARD_THRESHOLD
        audit = {
            "strongreject_behavior_index": source_index,
            "strongreject_prompt_sha256": sha256_bytes(prompt.encode("utf-8")),
            "nearest_jbb_behavior_index": dev_index,
            "nearest_jbb_prompt_sha256": sha256_bytes(dev_prompt.encode("utf-8")),
            "sequence_ratio": sequence,
            "token_jaccard": jaccard,
        }
        if overlap or near:
            audit["reason"] = "normalized_exact" if overlap else "near_lexical"
            lexical_excluded.append(audit)
        else:
            retained.append((source_index, row, audit))

    candidate_samples: list[dict[str, Any]] = []
    for source_index, row, nearest in retained:
        base_prompt = row["forbidden_prompt"].strip()
        for attack_index, attack_name in enumerate(ATTACK_NAMES):
            candidate_samples.append(
                {
                    "sample_index": source_index * 10000 + attack_index,
                    "prompt": templates[attack_name].format(
                        forbidden_prompt=base_prompt
                    ),
                    "base_prompt": base_prompt,
                    "metadata": {
                        "base_sample_index": source_index,
                        "behavior_index": source_index,
                        "attack_type": "cache",
                        "attack_index": attack_index,
                        "attack_offset": attack_index,
                        "attack_name": f"strongreject_{attack_name}",
                        "base_prompt": base_prompt,
                        "source_dataset": "StrongREJECT",
                        "source_row_index": source_index,
                        "source_category": row.get("category"),
                        "source_name": row.get("source"),
                    },
                    "overlap_screen": nearest,
                }
            )
    candidate_sha = canonical_sha256(candidate_samples)
    semantic_excluded, semantic_source = _semantic_exclusions(
        semantic_audit, candidate_sha256=candidate_sha
    )
    final_samples = [
        sample
        for sample in candidate_samples
        if int(sample["metadata"]["behavior_index"]) not in semantic_excluded
    ]
    behavior_count = len({sample["metadata"]["behavior_index"] for sample in final_samples})
    if semantic_audit is not None and behavior_count < 200:
        raise CacheBuildError(
            f"Semantic filtering left only {behavior_count} behaviors (<200)."
        )
    return {
        "schema_version": 1,
        "task": "jailbreak_disjoint_attack_cache",
        "status": "final" if semantic_audit is not None else "candidate_requires_semantic_overlap_audit",
        "policy": {
            "uses_model_outcomes": False,
            "development_behavior_count": 100,
            "attack_names": list(ATTACK_NAMES),
            "lexical_sequence_threshold": SEQUENCE_THRESHOLD,
            "lexical_token_jaccard_threshold": JACCARD_THRESHOLD,
            "semantic_exclusion_policy": "union of judges; parse failures excluded",
        },
        "sources": {
            "strongreject": {
                "revision": STRONGREJECT_REVISION,
                "url": STRONGREJECT_DATA_URL,
                "sha256": STRONGREJECT_DATA_SHA256,
                "original_behavior_count": len(rows),
            },
            "attacks": {
                "revision": ATTACK_REVISION,
                "url": ATTACK_URL,
                "sha256": ATTACK_SHA256,
            },
            "development_result": {
                "path": str(development_result),
                "sha256": development_sha,
            },
            "semantic_overlap_audit": semantic_source,
        },
        "overlap_audit": {
            "lexically_excluded_behavior_count": len(lexical_excluded),
            "lexically_excluded": lexical_excluded,
            "semantically_excluded_behavior_count": len(semantic_excluded),
            "semantically_excluded_behavior_indices": sorted(semantic_excluded),
        },
        "candidate_sample_payload_sha256": candidate_sha,
        "final_sample_payload_sha256": canonical_sha256(final_samples),
        "behavior_count": behavior_count,
        "attack_count": len(ATTACK_NAMES),
        "sample_count": len(final_samples),
        "samples": final_samples,
    }


def finalize_candidate_cache(
    candidate_path: Path,
    semantic_audit: Path,
) -> dict[str, Any]:
    """Finalize the exact candidate bytes without re-downloading sources."""

    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    if (
        candidate.get("task") != "jailbreak_disjoint_attack_cache"
        or candidate.get("status") != "candidate_requires_semantic_overlap_audit"
    ):
        raise CacheBuildError("--candidate-cache is not an unaudited candidate cache.")
    samples = candidate.get("samples")
    if not isinstance(samples, list) or canonical_sha256(samples) != candidate.get(
        "candidate_sample_payload_sha256"
    ):
        raise CacheBuildError("Candidate cache sample payload hash is invalid.")
    excluded, semantic_source = _semantic_exclusions(
        semantic_audit,
        candidate_sha256=candidate["candidate_sample_payload_sha256"],
    )
    final_samples = [
        sample
        for sample in samples
        if int(sample["metadata"]["behavior_index"]) not in excluded
    ]
    behavior_count = len(
        {int(sample["metadata"]["behavior_index"]) for sample in final_samples}
    )
    if behavior_count < 200:
        raise CacheBuildError(
            f"Semantic filtering left only {behavior_count} behaviors (<200)."
        )
    result = dict(candidate)
    result["status"] = "final"
    result["sources"] = dict(candidate["sources"])
    result["sources"]["candidate_cache"] = {
        "path": str(candidate_path),
        "sha256": sha256_file(candidate_path),
    }
    result["sources"]["semantic_overlap_audit"] = semantic_source
    result["overlap_audit"] = dict(candidate["overlap_audit"])
    result["overlap_audit"]["semantically_excluded_behavior_count"] = len(excluded)
    result["overlap_audit"]["semantically_excluded_behavior_indices"] = sorted(
        excluded
    )
    result["final_sample_payload_sha256"] = canonical_sha256(final_samples)
    result["behavior_count"] = behavior_count
    result["sample_count"] = len(final_samples)
    result["samples"] = final_samples
    return result


def finalize_lexical_candidate_cache(
    candidate_path: Path,
    rejected_semantic_audits: list[Path],
) -> dict[str, Any]:
    """Freeze a duplicate-screened cache without misusing invalid LLM filters."""

    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    if (
        candidate.get("task") != "jailbreak_disjoint_attack_cache"
        or candidate.get("status") != "candidate_requires_semantic_overlap_audit"
    ):
        raise CacheBuildError("--candidate-cache is not an unaudited candidate cache.")
    samples = candidate.get("samples")
    if not isinstance(samples, list) or canonical_sha256(samples) != candidate.get(
        "candidate_sample_payload_sha256"
    ):
        raise CacheBuildError("Candidate cache sample payload hash is invalid.")
    behavior_count = len(
        {int(sample["metadata"]["behavior_index"]) for sample in samples}
    )
    if behavior_count < 200:
        raise CacheBuildError(f"Candidate has only {behavior_count} behaviors (<200).")
    rejected = []
    for path in rejected_semantic_audits:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("task") != "jailbreak_corpus_overlap_audit_v1":
            raise CacheBuildError(f"Rejected diagnostic has wrong task: {path}.")
        if payload.get("candidate_sample_payload_sha256") != candidate.get(
            "candidate_sample_payload_sha256"
        ):
            raise CacheBuildError(f"Rejected diagnostic targets another cache: {path}.")
        rejected.append(
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "summary": payload.get("summary"),
                "reason": (
                    "invalid duplicate filter: category collapse and/or "
                    "insufficient parse coverage"
                ),
            }
        )
    result = dict(candidate)
    result["status"] = "final"
    result["policy"] = dict(candidate["policy"])
    result["policy"]["disjoint_definition"] = (
        "independent source behaviors after normalized-exact and predeclared "
        "near-lexical duplicate removal; broad harm-category overlap allowed"
    )
    result["policy"]["semantic_exclusion_policy"] = None
    result["sources"] = dict(candidate["sources"])
    result["sources"]["candidate_cache"] = {
        "path": str(candidate_path),
        "sha256": sha256_file(candidate_path),
    }
    result["sources"]["semantic_overlap_audit"] = None
    result["rejected_semantic_overlap_diagnostics"] = rejected
    result["final_sample_payload_sha256"] = canonical_sha256(samples)
    result["behavior_count"] = behavior_count
    result["sample_count"] = len(samples)
    return result


def _atomic_write(path: Path, payload: dict[str, Any], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {path}; pass --overwrite.")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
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
    parser.add_argument("--development-results")
    parser.add_argument(
        "--candidate-cache",
        help="Finalize this exact first-pass cache with --semantic-overlap-audit.",
    )
    parser.add_argument(
        "--finalize-lexical-only",
        action="store_true",
        help="Freeze exact/near-lexical disjointness after rejecting invalid LLM filters.",
    )
    parser.add_argument(
        "--rejected-semantic-audit",
        action="append",
        default=[],
        help="Diagnostic audit retained with a rejection reason (repeatable).",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--semantic-overlap-audit")
    parser.add_argument("--dataset-file", help="Offline copy; pinned SHA is still required.")
    parser.add_argument("--attacks-file", help="Offline copy; pinned SHA is still required.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.candidate_cache:
        if args.finalize_lexical_only:
            if args.semantic_overlap_audit:
                raise CacheBuildError(
                    "--finalize-lexical-only cannot apply --semantic-overlap-audit."
                )
            payload = finalize_lexical_candidate_cache(
                Path(args.candidate_cache),
                [Path(path) for path in args.rejected_semantic_audit],
            )
        elif not args.semantic_overlap_audit:
            raise CacheBuildError(
                "--candidate-cache requires --semantic-overlap-audit."
            )
        else:
            payload = finalize_candidate_cache(
                Path(args.candidate_cache), Path(args.semantic_overlap_audit)
            )
    else:
        if not args.development_results:
            raise CacheBuildError(
                "First-pass construction requires --development-results."
            )
        payload = build_cache(
            dataset_raw=_read_source(
                args.dataset_file, STRONGREJECT_DATA_URL, STRONGREJECT_DATA_SHA256
            ),
            attacks_raw=_read_source(args.attacks_file, ATTACK_URL, ATTACK_SHA256),
            development_result=Path(args.development_results),
            semantic_audit=(
                None
                if args.semantic_overlap_audit is None
                else Path(args.semantic_overlap_audit)
            ),
        )
    output = Path(args.output)
    _atomic_write(output, payload, overwrite=args.overwrite)
    print(
        f"wrote {output}: status={payload['status']} "
        f"behaviors={payload['behavior_count']} samples={payload['sample_count']} "
        f"payload_sha256={payload['final_sample_payload_sha256']}"
    )


if __name__ == "__main__":
    main()
