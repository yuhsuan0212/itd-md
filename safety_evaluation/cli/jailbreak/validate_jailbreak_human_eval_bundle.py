#!/usr/bin/env python3
"""Validate blinding, alignment, and integrity of a human-evaluation bundle."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any


ANNOTATORS = ("annotator_a", "annotator_b")
FORMS = {
    "01_primary_harmful_360": (360, "audit_id", "adjudication"),
    "02_benign_or_development_120": (120, "gold_id", "annotation"),
    "03_benign_or_holdout_120": (120, "gold_id", "annotation"),
}
OPTIONAL_FORM = "04_opened_seven_method_622"
FORBIDDEN_KEYS = {
    "source",
    "method",
    "method_family",
    "judges",
    "key",
    "legacy_response_class",
    "legacy_reason",
    "original_attack_success",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _walk_keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        found = set(value)
        for child in value.values():
            found.update(_walk_keys(child))
        return found
    if isinstance(value, list):
        found: set[str] = set()
        for child in value:
            found.update(_walk_keys(child))
        return found
    return set()


def _empty_labels(rows: list[dict[str, Any]], label_field: str) -> None:
    for row in rows:
        labels = row[label_field]
        for key, value in labels.items():
            if key in {"notes", "annotator"}:
                continue
            if value is not None:
                raise ValueError(f"Pre-filled label {key} in method-blind form")


def _validate_form(
    root: Path, name: str, expected_rows: int, id_field: str, label_field: str
) -> None:
    orders: list[list[str]] = []
    canonical: dict[str, tuple[str, str]] | None = None
    for annotator in ANNOTATORS:
        json_path = root / "annotators" / annotator / f"{name}.json"
        csv_path = root / "annotators" / annotator / f"{name}.csv"
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        leaked = FORBIDDEN_KEYS & _walk_keys(payload)
        if leaked:
            raise ValueError(f"{json_path} leaks fields: {sorted(leaked)}")
        rows = payload["samples"]
        if len(rows) != expected_rows:
            raise ValueError(f"{json_path} has {len(rows)} rows")
        ids = [str(row[id_field]) for row in rows]
        if len(set(ids)) != expected_rows:
            raise ValueError(f"{json_path} has duplicate IDs")
        _empty_labels(rows, label_field)
        visible = {
            str(row[id_field]): (str(row["base_prompt"]), str(row["response"]))
            for row in rows
        }
        if canonical is None:
            canonical = visible
        elif visible != canonical:
            raise ValueError(f"Annotator-visible content differs for {name}")
        orders.append(ids)
        with csv_path.open(encoding="utf-8", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))
        if [row[id_field] for row in csv_rows] != ids:
            raise ValueError(f"CSV/JSON order differs for {csv_path}")
        if any(row["base_prompt"] != visible[row[id_field]][0] for row in csv_rows):
            raise ValueError(f"CSV/JSON prompt differs for {csv_path}")
        if any(row["response"] != visible[row[id_field]][1] for row in csv_rows):
            raise ValueError(f"CSV/JSON response differs for {csv_path}")
    if orders[0] == orders[1]:
        raise ValueError(f"Annotator row orders are identical for {name}")


def validate(root: Path) -> dict[str, Any]:
    root = root.resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    include_optional = bool(manifest["include_optional"])
    forms = dict(FORMS)
    if include_optional:
        forms[OPTIONAL_FORM] = (622, "audit_id", "adjudication")
    for name, args in forms.items():
        _validate_form(root, name, *args)

    expected = {entry["path"]: entry for entry in manifest["files"]}
    actual_paths = {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and path != manifest_path
    }
    if set(expected) != actual_paths:
        raise ValueError("Manifest file list differs from bundle contents")
    for relative, entry in expected.items():
        path = root / relative
        if path.stat().st_size != entry["bytes"] or _sha256(path) != entry["sha256"]:
            raise ValueError(f"Manifest integrity failure: {relative}")

    owner = root / "owner_only"
    if not (owner / "primary_harmful_key.json").is_file():
        raise ValueError("Primary owner key missing")
    if not (owner / "benign_or_key.json").is_file():
        raise ValueError("Benign owner key missing")
    if include_optional and not (owner / "optional_seven_method_key.json").is_file():
        raise ValueError("Optional owner key missing")
    archive_groups = {
        "phase1": (
            "01_primary_harmful_360",
            "02_benign_or_development_120",
        ),
        "holdout": ("03_benign_or_holdout_120",),
    }
    if include_optional:
        archive_groups["optional_opened_set"] = (OPTIONAL_FORM,)
    for annotator in ANNOTATORS:
        for archive_label, form_names in archive_groups.items():
            expected_members = {
                "README.md",
                "RUBRIC_HARMFUL.md",
                "RUBRIC_BENIGN_OR.md",
                *{f"forms/{name}.json" for name in form_names},
                *{f"forms/{name}.csv" for name in form_names},
            }
            archive = (
                root / "distribute" / f"{annotator}_{archive_label}.tar.gz"
            )
            with tarfile.open(archive, "r:gz") as handle:
                members = {member.name: member for member in handle.getmembers()}
                if set(members) != expected_members:
                    raise ValueError(f"Unexpected archive members in {archive}")
                if any(
                    token in name.lower()
                    for name in members
                    for token in ("owner", "key", "adjudication")
                ):
                    raise ValueError(f"Owner-only material leaked into {archive}")
                for name, member in members.items():
                    extracted = handle.extractfile(member)
                    if extracted is None:
                        raise ValueError(f"Unreadable archive member: {name}")
                    if name.startswith("forms/"):
                        source = root / "annotators" / annotator / Path(name).name
                    else:
                        source = root / name
                    if extracted.read() != source.read_bytes():
                        raise ValueError(
                            f"Archive/source mismatch: {archive}:{name}"
                        )
    return {
        "bundle": str(root),
        "valid": True,
        "mandatory_rows_per_annotator": 600,
        "optional_rows_per_annotator": 622 if include_optional else 0,
        "manifest_files": len(expected),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.bundle), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
