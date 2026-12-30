"""Version names (plan Section 10.3) and run metadata (plan Section 10.2).

Every run logs its git commit, library versions, config and data version, so that every
number in a report can be traced back to the run that produced it.
"""

from __future__ import annotations

import platform
import re
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

# Models are sona-vX.Y since the rename of 2026-12-21 (owner decision D22); models made
# before it keep their plane-vX.Y names.
_VERSION_RE = re.compile(r"^(sona|plane|data|eval)-v(\d+)\.(\d+)$")
MODEL_KINDS = ("sona", "plane")

DEFAULT_LIBRARIES = (
    "sona",
    "tokenizers",
    "huggingface-hub",
    "pyyaml",
    "numpy",
    "torch",
    "transformers",
    "datasets",
    "peft",
)


def parse_version_name(name: str) -> tuple[str, int, int]:
    """Split ``sona-v1.0`` / ``data-v1.2`` / ``eval-v1.0`` into (kind, major, minor).

    Raises ``ValueError`` for any other spelling, so misnamed artifacts fail early.
    """
    match = _VERSION_RE.match(name)
    if match is None:
        raise ValueError(
            f"Invalid version name {name!r}: expected sona-vX.Y (or the older plane-vX.Y), "
            "data-vX.Y or eval-vX.Y"
        )
    kind, major, minor = match.groups()
    return kind, int(major), int(minor)


def is_valid_version_name(name: str, kind: str | None = None) -> bool:
    """Return True if ``name`` is a valid version name (optionally of one ``kind``)."""
    try:
        parsed_kind, _, _ = parse_version_name(name)
    except ValueError:
        return False
    return kind is None or parsed_kind == kind


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def git_state(repo_dir: str | Path = ".") -> dict[str, Any]:
    """Return the current commit, branch and whether the working tree has changes."""
    repo_dir = Path(repo_dir)
    status = _git(["status", "--porcelain"], repo_dir)
    return {
        "commit": _git(["rev-parse", "HEAD"], repo_dir),
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], repo_dir),
        "dirty": None if status is None else bool(status),
    }


def library_versions(names: tuple[str, ...] = DEFAULT_LIBRARIES) -> dict[str, str]:
    """Return installed versions of the given distributions (missing ones are skipped)."""
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def run_metadata(
    config: dict[str, Any] | None = None,
    *,
    config_path: str | Path | None = None,
    data_version: str | None = None,
    model_version: str | None = None,
    seed: int | None = None,
    repo_dir: str | Path = ".",
) -> dict[str, Any]:
    """Collect everything a run must log: time, git state, versions, config and seed."""
    if data_version is not None and not is_valid_version_name(data_version):
        raise ValueError(f"Invalid data version name: {data_version!r}")
    if model_version is not None and not any(
        is_valid_version_name(model_version, kind=kind) for kind in MODEL_KINDS
    ):
        raise ValueError(f"Invalid model version name: {model_version!r}")
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(repo_dir),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": library_versions(),
        "config_path": None if config_path is None else str(config_path),
        "config": config,
        "data_version": data_version,
        "model_version": model_version,
        "seed": seed,
    }
