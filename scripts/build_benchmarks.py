"""Build the benchmark test files from the downloads and check them against the paper's.

    python scripts/build_benchmarks.py [--config configs/benchmarks.yaml]

Writes ``data/eval/eval-v1.0-public/benchmarks/*.jsonl`` with the loaders of
``src/sona/eval/benchmarks.py``, freezes the folder (manifest, checksums, read-only files) and
compares every file with ``configs/eval-v1.0-benchmarks.sha256``, the checksums of the frozen
test set the paper was scored on. A mismatch means the rows differ from the paper's.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  (must run before the sona imports)
from sona.eval import benchmarks, freeze
from sona.utils.io import load_yaml, sha256_file

EXPECTED = Path("configs/eval-v1.0-benchmarks.sha256")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/benchmarks.yaml"))
    args = parser.parse_args()
    config = load_yaml(args.config)
    eval_dir = Path(config["eval_dir"])
    if not freeze.is_frozen(eval_dir):
        files = benchmarks.build_benchmarks(Path(config["raw_dir"]), config["benchmarks"])
        listing = []
        for item in files:
            entry = freeze.entry(
                path=item.path,
                set_name=item.set,
                split=item.split,
                kind=item.kind,
                rows=len(item.rows),
                decontam_fields=item.decontam_fields,
                source=item.source,
                language=item.language,
                labels=item.labels,
                dropped=item.dropped,
                notes=item.notes,
                extra=item.extra,
            )
            listing.append((entry, item.rows))
            print(f"  {item.set}.{item.split}: {len(item.rows)} rows", flush=True)
        freeze.write_part(eval_dir, "benchmarks", listing)
        freeze.freeze(eval_dir, config["version"])
    problems = freeze.verify(eval_dir)
    for line in EXPECTED.read_text(encoding="utf-8").splitlines():
        expected, path = line.split("  ", 1)
        target = eval_dir / path
        if not target.exists():
            problems.append(f"missing: {path}")
        elif sha256_file(target) != expected:
            problems.append(f"differs from the paper's file: {path}")
    for problem in problems:
        print("PROBLEM:", problem)
    if problems:
        return 1
    print(f"{eval_dir}: every file is identical to the one the paper used")
    return 0


if __name__ == "__main__":
    sys.exit(main())
