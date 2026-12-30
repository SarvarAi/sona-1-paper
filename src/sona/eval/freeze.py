"""Write, list and freeze the files of an eval version (plan Section 4.6).

An eval version is a folder ``data/eval/<version>/``. It is built in parts (benchmarks, the
task sets, the human and safety sets). Every part writes its JSON Lines files and one
listing under ``parts/``. ``freeze`` then checks every file, writes ``MANIFEST.json`` with a
SHA-256 per file and one for the whole tree, and makes the files read-only.

A frozen version is never changed: ``write_part`` and ``freeze`` refuse to touch a folder
that already has a manifest. A correction is a new version (``eval-v1.1``).
"""

from __future__ import annotations

import datetime as dt
import json
import stat
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from sona.utils.io import read_jsonl, sha256_file, sha256_text, write_json, write_jsonl

MANIFEST = "MANIFEST.json"


class FrozenError(RuntimeError):
    """Raised on an attempt to change a frozen eval version."""


def is_frozen(eval_dir: str | Path) -> bool:
    return (Path(eval_dir) / MANIFEST).exists()


def entry(
    *,
    path: str,
    set_name: str,
    split: str,
    kind: str,
    rows: int,
    decontam_fields: list[str],
    source: str,
    language: str,
    labels: list[str] | None = None,
    dropped: int = 0,
    notes: str = "",
    review: str = "published",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the manifest entry of one file.

    ``review`` says who stands behind the labels or references: ``published`` (a public
    benchmark, copied as is), ``derived`` (made by rule from corpus text), ``agent`` (written
    by the agent and not yet checked by a native speaker) or ``human`` (checked by a person).
    """
    if review not in ("published", "derived", "agent", "human"):
        raise ValueError(f"Unknown review status: {review!r}")
    result = {
        "path": path,
        "set": set_name,
        "split": split,
        "kind": kind,
        "rows": rows,
        "language": language,
        "source": source,
        "review": review,
        "decontam_fields": decontam_fields,
    }
    if labels is not None:
        result["labels"] = labels
    if dropped:
        result["dropped_rows"] = dropped
    if notes:
        result["notes"] = notes
    if extra:
        result.update(extra)
    return result


def write_part(
    eval_dir: str | Path,
    part: str,
    files: Iterable[tuple[dict[str, Any], list[dict[str, Any]]]],
    *,
    info: dict[str, Any] | None = None,
) -> Path:
    """Write the files of one part and its listing. ``files`` yields ``(entry, rows)``."""
    eval_dir = Path(eval_dir)
    if is_frozen(eval_dir):
        raise FrozenError(f"{eval_dir} is frozen; build a new eval version instead")
    entries = []
    for item, rows in files:
        if item["rows"] != len(rows):
            raise ValueError(f"{item['path']}: entry says {item['rows']} rows, got {len(rows)}")
        ids = [row["id"] for row in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{item['path']}: duplicate ids")
        write_jsonl(eval_dir / item["path"], rows)
        entries.append(item)
    return write_json(
        eval_dir / "parts" / f"{part}.json", {"part": part, **(info or {}), "files": entries}
    )


def read_parts(eval_dir: str | Path) -> list[dict[str, Any]]:
    """Return the listings of every part, sorted by part name."""
    folder = Path(eval_dir) / "parts"
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))]


def tree_sha256(entries: list[dict[str, Any]]) -> str:
    """One checksum for the whole version: the hash of the sorted ``sha256  path`` lines."""
    lines = sorted(f"{item['sha256']}  {item['path']}" for item in entries)
    return sha256_text("\n".join(lines) + "\n")


def freeze(
    eval_dir: str | Path, version: str, *, metadata: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Check every listed file, write the manifest and make the version read-only."""
    eval_dir = Path(eval_dir)
    if is_frozen(eval_dir):
        raise FrozenError(f"{eval_dir} is already frozen")
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for part in read_parts(eval_dir):
        for item in part["files"]:
            if item["path"] in seen:
                raise ValueError(f"{item['path']} is listed by two parts")
            seen.add(item["path"])
            path = eval_dir / item["path"]
            count = sum(1 for _ in read_jsonl(path))
            if count != item["rows"]:
                raise ValueError(f"{item['path']}: listed {item['rows']} rows, file has {count}")
            entries.append(
                {
                    **item,
                    "part": part["part"],
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    if not entries:
        raise ValueError(f"{eval_dir} has no parts to freeze")
    manifest = {
        "version": version,
        "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "tree_sha256": tree_sha256(entries),
        "files_total": len(entries),
        "rows_total": sum(item["rows"] for item in entries),
        "metadata": metadata or {},
        "files": entries,
    }
    write_json(eval_dir / MANIFEST, manifest)
    sums = "".join(
        f"{item['sha256']}  {item['path']}\n" for item in sorted(entries, key=lambda e: e["path"])
    )
    (eval_dir / "SHA256SUMS").write_text(sums, encoding="utf-8")
    read_only = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
    for item in entries:
        (eval_dir / item["path"]).chmod(read_only)
    for name in (MANIFEST, "SHA256SUMS"):
        (eval_dir / name).chmod(read_only)
    return manifest


def verify(eval_dir: str | Path) -> list[str]:
    """Compare a frozen version with its manifest. Returns the problems found (empty = fine)."""
    eval_dir = Path(eval_dir)
    manifest = json.loads((eval_dir / MANIFEST).read_text(encoding="utf-8"))
    problems = []
    for item in manifest["files"]:
        path = eval_dir / item["path"]
        if not path.exists():
            problems.append(f"missing: {item['path']}")
        elif sha256_file(path) != item["sha256"]:
            problems.append(f"changed: {item['path']}")
    if tree_sha256(manifest["files"]) != manifest["tree_sha256"]:
        problems.append("tree checksum does not match the file list")
    return problems
