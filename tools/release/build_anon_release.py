#!/usr/bin/env python3
"""Build a reproducible, identity-scrubbed bundle from the current HEAD.

The tracked tree is exported from ``HEAD`` and private reference material is
excluded. The completed archive replaces the previous bundle only after its
manifest and configured identifying-string checks pass.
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
    "RECONCILIATION.md",
    "RESULTS_MANIFEST.md",
    "jailbreak_evaluation_spec.md",
    "jailbreak_exp.md",
    "jailbreak_plan.md",
}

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


def export_head(destination: Path) -> Path:
    archive_bytes = bytes(git("archive", "--format=tar", "HEAD", text=False))
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:") as archive:
        archive.extractall(destination, filter="data")

    root = destination
    shutil.rmtree(root / ".reference", ignore_errors=True)
    for private_path in FORBIDDEN_RELEASE_PATHS:
        (root / private_path).unlink(missing_ok=True)
    return root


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
