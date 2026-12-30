"""Tests for shared helpers: io, seeds and versioning."""

import hashlib
import random

import pytest

from sona.utils.io import (
    load_yaml,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)
from sona.utils.seeds import set_seed
from sona.utils.versioning import (
    is_valid_version_name,
    parse_version_name,
    run_metadata,
)


def test_jsonl_round_trip(tmp_path):
    rows = [{"text": "oʻzbek tili"}, {"text": "ўзбек тили", "n": 2}]
    path = tmp_path / "nested" / "rows.jsonl"
    assert write_jsonl(path, rows) == 2
    assert list(read_jsonl(path)) == rows
    # Non-ASCII text is stored as is, not escaped.
    assert "ўзбек" in path.read_text(encoding="utf-8")


def test_read_jsonl_reports_bad_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"a": 1}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
        list(read_jsonl(path))


def test_write_json_and_load_yaml(tmp_path):
    path = write_json(tmp_path / "out" / "result.json", {"key": "qiymat", "n": 1})
    # JSON is a subset of YAML, so the YAML loader can read it back.
    assert load_yaml(path) == {"key": "qiymat", "n": 1}


def test_sha256(tmp_path):
    path = tmp_path / "file.bin"
    path.write_bytes(b"plane" * 1000)
    assert sha256_file(path, chunk_size=7) == hashlib.sha256(b"plane" * 1000).hexdigest()
    assert sha256_text("plane") == hashlib.sha256(b"plane").hexdigest()


def test_set_seed_is_reproducible():
    seeded = set_seed(123)
    first = [random.random() for _ in range(3)]
    set_seed(123)
    assert [random.random() for _ in range(3)] == first
    assert seeded["python"] is True


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("plane-v1.0", ("plane", 1, 0)),
        ("sona-v1.0", ("sona", 1, 0)),
        ("data-v1.12", ("data", 1, 12)),
        ("eval-v2.3", ("eval", 2, 3)),
    ],
)
def test_parse_version_name(name, expected):
    assert parse_version_name(name) == expected


@pytest.mark.parametrize(
    "name",
    [
        "plane-1.0",
        "plane-v1",
        "Plane-v1.0",
        "plane_v1.0",
        "model-v1.0",
        "plane-v1.0-rc1",
        "Sona-v1.0",
    ],
)
def test_invalid_version_names(name):
    assert not is_valid_version_name(name)
    with pytest.raises(ValueError):
        parse_version_name(name)


def test_version_kind_check():
    assert is_valid_version_name("data-v1.0", kind="data")
    assert not is_valid_version_name("data-v1.0", kind="plane")


def test_run_metadata_contents(tmp_path):
    meta = run_metadata(
        {"lr": 1e-4}, config_path="configs/x.yaml", data_version="data-v1.0", seed=42
    )
    assert meta["config"] == {"lr": 1e-4}
    assert meta["config_path"] == "configs/x.yaml"
    assert meta["data_version"] == "data-v1.0"
    assert meta["seed"] == 42
    assert set(meta["git"]) == {"commit", "branch", "dirty"}
    assert "pyyaml" in meta["libraries"]
    assert meta["timestamp_utc"].endswith("+00:00")

    # Outside a git repository the git fields are empty instead of failing.
    outside = run_metadata(repo_dir=tmp_path)
    assert outside["git"]["commit"] is None


def test_run_metadata_rejects_bad_names():
    with pytest.raises(ValueError):
        run_metadata(data_version="v1.0")
    with pytest.raises(ValueError):
        run_metadata(model_version="data-v1.0")
