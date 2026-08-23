#!/usr/bin/env python3
"""Build the deterministic anonymized release bundle from the current HEAD.

The tracked tree is exported exactly from ``HEAD``. Private write-ups are
excluded, while the four registered linear-head reports and their scheduler
provenance are added under ``reports/``. The completed archive replaces the
previous bundle only after its manifest and anonymity checks pass.
"""

from __future__ import annotations

import getpass
import gzip
import io
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "output" / "anon_release"
ARCHIVE_PATH = OUTPUT_DIR / "itd-md-anon.tar.gz"
MANIFEST_PATH = OUTPUT_DIR / "manifest.txt"
ARCHIVE_ROOT = "itd-md-anon"
FORBIDDEN_RELEASE_PATHS = {
    "CLAUDE.md",
    "jailbreak_exp.md",
    "jailbreak_plan.md",
}

REPORT_SOURCES = (
    ".reference/linear_head_campaign.md",
    ".reference/linear_head_closeout.md",
    ".reference/linear_head_harvest.md",
    ".reference/linear_head_validation_spec.md",
)
JOB_PROVENANCE = REPO_ROOT / "output" / "linear_campaign" / "job_provenance.csv"
PROVENANCE_README = """# Provenance notes (anonymized bundle)

1. Pre-registration: `linear_head_validation_spec.md` reproduces the
   registration directives verbatim. The spec was issued in writing on
   2026-07-05 before Tier-1 launch but was materialized as a file only on
   2026-07-07, so FILE MTIMES DO NOT EVIDENCE REGISTRATION TIME. The
   verifiable timing evidence is `job_provenance.csv` (scheduler-recorded
   submission timestamps): Tier-0 kill-switch runs (164632/164633, submitted
   2026-07-04T23:27) and the Tier-0b audit (164635) complete before the
   Tier-1 sweep is submitted (164711, 2026-07-05T00:56); Tier-2 (164944,
   164994) launches only after the second-seed acceptance; the tier gates of
   the spec are checkable against this chronology.
2. File mtimes in the bundle are normalized to the source commit timestamp;
   they do not evidence authoring or registration time.
3. Job IDs are cluster-local scheduler IDs on an anonymized Slurm account;
   they are retained solely so reviewers can verify the registration-before-
   results ordering and per-run attribution used throughout the reports.
"""

EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
SBATCH_ACCOUNT_RE = re.compile(
    r"(?m)^(\s*#SBATCH\s+(?:--account=|-A\s+))([^\s#]+)"
)
SBATCH_MAIL_RE = re.compile(
    r"(?m)^(\s*#SBATCH\s+(?:--mail-user=))([^\s#]+)"
)


def git(*args: str, text: bool = True) -> str | bytes:
    return subprocess.check_output(
        ["git", *args], cwd=REPO_ROOT, text=text
    )


def optional_git_config(key: str) -> str | None:
    try:
        value = str(git("config", "--get", key)).strip()
    except subprocess.CalledProcessError:
        return None
    return value or None


def sensitive_tokens() -> set[str]:
    tokens = {
        str(REPO_ROOT),
        getpass.getuser(),
    }
    for key in ("user.name", "user.email"):
        value = optional_git_config(key)
        if value:
            tokens.add(value)
    try:
        remote = str(git("remote", "get-url", "origin")).strip()
    except subprocess.CalledProcessError:
        remote = ""
    if remote:
        tokens.add(remote)
        match = re.search(r"[/:]([^/:]+)/[^/]+(?:\.git)?$", remote)
        if match:
            tokens.add(match.group(1))
    return {token for token in tokens if len(token) >= 4}


def tracked_bytes(path: str) -> bytes:
    return bytes(git("show", f"HEAD:{path}", text=False))


def export_head(destination: Path) -> Path:
    archive_bytes = bytes(git("archive", "--format=tar", "HEAD", text=False))
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:") as archive:
        archive.extractall(destination, filter="data")

    root = destination
    shutil.rmtree(root / ".reference")
    for private_path in FORBIDDEN_RELEASE_PATHS:
        (root / private_path).unlink(missing_ok=True)
    return root


def add_reports(root: Path) -> None:
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    for source in REPORT_SOURCES:
        (reports_dir / Path(source).name).write_bytes(tracked_bytes(source))
    if not JOB_PROVENANCE.is_file():
        raise FileNotFoundError(
            f"Missing scheduler provenance required by the release: {JOB_PROVENANCE}"
        )
    shutil.copyfile(JOB_PROVENANCE, reports_dir / JOB_PROVENANCE.name)
    (reports_dir / "README_provenance.md").write_text(
        PROVENANCE_README, encoding="utf-8"
    )


def scrub_text_files(root: Path, tokens: set[str]) -> set[str]:
    discovered_accounts: set[str] = set()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue

        discovered_accounts.update(
            match.group(2) for match in SBATCH_ACCOUNT_RE.finditer(text)
        )
        text = text.replace(str(REPO_ROOT), "/path/to/repo")
        for token in sorted(tokens, key=len, reverse=True):
            replacement = "<EMAIL>" if "@" in token else "<USER>"
            text = text.replace(token, replacement)
        text = EMAIL_RE.sub("<EMAIL>", text)
        text = SBATCH_ACCOUNT_RE.sub(r"\1<SLURM_ACCOUNT>", text)
        text = SBATCH_MAIL_RE.sub(r"\1<EMAIL>", text)
        path.write_text(text, encoding="utf-8")
    return discovered_accounts


def manifest_for(root: Path) -> list[str]:
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    )


def verify_tree(root: Path, manifest: list[str], tokens: set[str]) -> None:
    forbidden_paths = sorted(FORBIDDEN_RELEASE_PATHS.intersection(manifest))
    if forbidden_paths:
        raise RuntimeError(f"Private paths remain in release: {forbidden_paths}")

    leaks: dict[str, list[str]] = {}
    for path_text in manifest:
        raw = (root / path_text).read_bytes()
        hits = [token for token in tokens if token.encode() in raw]
        if hits:
            leaks[path_text] = sorted(hits)
    if leaks:
        raise RuntimeError(f"Identifying-string scan failed: {leaks}")


def add_tree_to_tar(archive: tarfile.TarFile, root: Path, epoch: int) -> None:
    paths = [root, *sorted(root.rglob("*"), key=lambda p: p.as_posix())]
    for path in paths:
        relative = path.relative_to(root)
        arcname = ARCHIVE_ROOT if relative == Path(".") else f"{ARCHIVE_ROOT}/{relative.as_posix()}"
        info = archive.gettarinfo(str(path), arcname=arcname)
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mtime = epoch
        if path.is_file():
            with path.open("rb") as handle:
                archive.addfile(info, handle)
        else:
            archive.addfile(info)


def write_archive(root: Path, destination: Path, epoch: int) -> None:
    with destination.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=epoch) as gz:
            with tarfile.open(fileobj=gz, mode="w") as archive:
                add_tree_to_tar(archive, root, epoch)


def verify_archive(path: Path, manifest: list[str]) -> None:
    with tarfile.open(path, mode="r:gz") as archive:
        archived_files = sorted(
            member.name.removeprefix(f"{ARCHIVE_ROOT}/")
            for member in archive.getmembers()
            if member.isfile()
        )
        if archived_files != manifest:
            raise RuntimeError("Archive contents do not match generated manifest.")
        if any(member.uid != 0 or member.gid != 0 for member in archive.getmembers()):
            raise RuntimeError("Archive ownership was not anonymized.")


def main() -> None:
    if str(git("status", "--porcelain=v1")).strip():
        raise RuntimeError("Release bundle must be built from a clean committed HEAD.")

    epoch = int(str(git("show", "-s", "--format=%ct", "HEAD")).strip())
    tokens = sensitive_tokens()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=".itd-md-anon-",
        dir=OUTPUT_DIR,
    ) as tmp:
        tmp_path = Path(tmp)
        root = export_head(tmp_path / "tree")
        add_reports(root)
        accounts = scrub_text_files(root, tokens)
        scan_tokens = tokens | {value for value in accounts if len(value) >= 4}
        manifest = manifest_for(root)
        verify_tree(root, manifest, scan_tokens)

        archive_tmp = tmp_path / ARCHIVE_PATH.name
        manifest_tmp = tmp_path / MANIFEST_PATH.name
        write_archive(root, archive_tmp, epoch)
        manifest_tmp.write_text("\n".join(manifest) + "\n", encoding="utf-8")
        verify_archive(archive_tmp, manifest)

        os.replace(archive_tmp, ARCHIVE_PATH)
        os.replace(manifest_tmp, MANIFEST_PATH)

    print(
        f"Built {ARCHIVE_PATH.relative_to(REPO_ROOT)}: "
        f"{len(manifest)} files, {ARCHIVE_PATH.stat().st_size} bytes"
    )
    print(f"Manifest: {MANIFEST_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
