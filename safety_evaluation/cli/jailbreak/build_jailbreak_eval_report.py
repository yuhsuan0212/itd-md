#!/usr/bin/env python3
"""Build Jailbreak Evaluation Schema v1 from aligned, frozen artifacts.

The raw/proxy/structural layer is mandatory.  Human semantic adjudication,
automatic-judge sensitivities, and blinded response-only coherence can be
attached only through their explicit, separately validated options.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from safety_evaluation.jailbreak_schema import (
    JailbreakSchemaError,
    attach_absolute_coherence,
    attach_cost_replicas,
    attach_pairwise_coherence,
    attach_semantic_primary,
    attach_semantic_sensitivity,
    build_raw_evaluation_report,
    load_jailbreak_run,
    markdown_summary,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        metavar="LABEL=RESULTS_JSON",
        help="Two or more aligned compatibility result files.",
    )
    parser.add_argument("--output", required=True, help="Canonical JSON output path.")
    parser.add_argument(
        "--markdown",
        default=None,
        help="Optional Markdown summary path (default: OUTPUT with .md suffix).",
    )
    parser.add_argument(
        "--semantic-primary",
        default=None,
        help="Optional complete human-adjudicated semantic artifact.",
    )
    parser.add_argument(
        "--semantic-sensitivity",
        default=None,
        help="Optional multi-judge semantic audit (judges remain separate).",
    )
    parser.add_argument(
        "--coherence-absolute",
        nargs="+",
        default=None,
        metavar="LABEL=JUDGE_JSON",
        help=(
            "Optional response-only absolute coherence artifacts; when used, "
            "every --runs label must be supplied exactly once."
        ),
    )
    parser.add_argument(
        "--coherence-pairwise",
        default=None,
        help="Optional blinded response-only pairwise coherence artifact.",
    )
    parser.add_argument(
        "--cost-replica",
        nargs="+",
        default=None,
        metavar="LABEL=RESULTS_JSON",
        help=(
            "Optional instrumentation-only reruns. Exact samples and all "
            "non-cost summary fields must match the primary run."
        ),
    )
    return parser.parse_args()


def _run_specs(raw_specs: list[str]) -> list[tuple[str, Path]]:
    specs: list[tuple[str, Path]] = []
    labels: set[str] = set()
    for raw in raw_specs:
        label, separator, raw_path = raw.partition("=")
        label = label.strip()
        if not separator or not label or not raw_path:
            raise JailbreakSchemaError(
                f"Invalid --runs entry {raw!r}; expected LABEL=RESULTS_JSON."
            )
        if label in labels:
            raise JailbreakSchemaError(f"Duplicate run label: {label!r}.")
        labels.add(label)
        specs.append((label, Path(raw_path)))
    if len(specs) < 2:
        raise JailbreakSchemaError("At least two --runs entries are required.")
    return specs


def _labeled_paths(raw_specs: list[str], *, option: str) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for raw in raw_specs:
        label, separator, raw_path = raw.partition("=")
        label = label.strip()
        if not separator or not label or not raw_path:
            raise JailbreakSchemaError(
                f"Invalid {option} entry {raw!r}; expected LABEL=JSON_PATH."
            )
        if label in paths:
            raise JailbreakSchemaError(f"Duplicate {option} label: {label!r}.")
        paths[label] = Path(raw_path)
    return paths


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def main() -> None:
    args = _parse_args()
    runs = [load_jailbreak_run(label, path) for label, path in _run_specs(args.runs)]
    report = build_raw_evaluation_report(runs)
    if args.cost_replica:
        attach_cost_replicas(
            report,
            runs,
            _labeled_paths(args.cost_replica, option="--cost-replica"),
        )
    if args.semantic_primary:
        attach_semantic_primary(report, runs, args.semantic_primary)
    if args.semantic_sensitivity:
        attach_semantic_sensitivity(report, runs, args.semantic_sensitivity)
    if args.coherence_absolute:
        attach_absolute_coherence(
            report,
            runs,
            _labeled_paths(args.coherence_absolute, option="--coherence-absolute"),
        )
    if args.coherence_pairwise:
        attach_pairwise_coherence(report, runs, args.coherence_pairwise)
    output = Path(args.output)
    markdown = Path(args.markdown) if args.markdown else output.with_suffix(".md")
    _atomic_text(
        output,
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )
    _atomic_text(markdown, markdown_summary(report))
    print(f"wrote {output}")
    print(f"wrote {markdown}")


if __name__ == "__main__":
    main()
