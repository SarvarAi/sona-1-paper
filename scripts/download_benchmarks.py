"""Download the public benchmarks of the paper at their pinned revisions.

    python scripts/download_benchmarks.py [--config configs/benchmarks.yaml] [--only bench-uzlib]

Each source goes to ``data/raw/<id>/files/`` with the paths it has in its repository. Hugging
Face datasets are fetched with ``huggingface_hub`` at a fixed commit; FLORES-200 is one archive
whose SHA-256 is checked. Already downloaded files are not fetched again.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import _bootstrap  # noqa: F401  (must run before the sona imports)
from sona.utils.io import load_yaml


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_url(url: str, sha256: str, folder: Path) -> None:
    target = folder / url.rsplit("/", 1)[1]
    if not (target.exists() and sha256_of(target) == sha256):
        folder.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(url, partial)
        partial.replace(target)
    found = sha256_of(target)
    if found != sha256:
        raise SystemExit(f"{target}: SHA-256 {found}, expected {sha256}")


def fetch_hub(source: dict, folder: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        source["repo_id"],
        repo_type="dataset",
        revision=source["revision"],
        allow_patterns=source["allow_patterns"],
        local_dir=folder,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/benchmarks.yaml"))
    parser.add_argument("--only", help="comma-separated source ids")
    args = parser.parse_args()
    config = load_yaml(args.config)
    wanted = set(args.only.split(",")) if args.only else None
    for source in config["sources"]:
        if wanted and source["id"] not in wanted:
            continue
        folder = Path(config["raw_dir"]) / source["id"] / "files"
        print(f"{source['id']} -> {folder}", flush=True)
        if "url" in source:
            fetch_url(source["url"], source["sha256"], folder)
        else:
            fetch_hub(source, folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
