"""Tests for the benchmark converters and for freezing an eval version."""

from __future__ import annotations

import json
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sona.eval import benchmarks, freeze
from sona.utils.io import read_jsonl


def test_answer_index_reads_letters_digits_and_numbers():
    assert benchmarks._answer_index("B") == 1
    assert benchmarks._answer_index("d") == 3
    assert benchmarks._answer_index("2") == 2
    assert benchmarks._answer_index(3) == 3
    assert benchmarks._answer_index("4", one_based=True) == 3


def test_as_list_reads_printed_lists():
    assert benchmarks._as_list("['20', '35', \"it's\"]") == ["20", "35", "it's"]
    assert benchmarks._as_list(["a", 1]) == ["a", "1"]


def test_mcq_rows_drop_unusable_items():
    items = [
        {"question": "Savol?", "choices": ["a", "b"], "answer": 1, "subject": "x"},
        {"question": " ", "choices": ["a", "b"], "answer": 0},
        {"question": "Savol?", "choices": ["a", ""], "answer": 0},
        {"question": "Savol?", "choices": ["a", "b"], "answer": 2},
    ]
    rows, dropped = benchmarks.mcq_rows("demo", "test", items)
    assert dropped == 3
    assert rows == [
        {
            "id": "demo:test:0",
            "question": "Savol?",
            "choices": ["a", "b"],
            "answer": 1,
            "subject": "x",
            "context": None,
            "meta": {},
        }
    ]


def test_stratified_split_keeps_class_shares_and_is_deterministic():
    labels = ["a"] * 600 + ["b"] * 300 + ["c"] * 100
    dev, subset, rest = benchmarks.stratified_split(labels, [100, 200], seed=7)
    assert len(dev) == 100 and len(subset) == 200 and len(rest) == 700
    assert Counter(labels[i] for i in dev) == {"a": 60, "b": 30, "c": 10}
    assert Counter(labels[i] for i in subset) == {"a": 120, "b": 60, "c": 20}
    assert not set(dev) & set(subset) and not set(dev) & set(rest)
    assert benchmarks.stratified_split(labels, [100, 200], seed=7) == [dev, subset, rest]
    assert benchmarks.stratified_split(labels, [100, 200], seed=8)[0] != dev


def test_news_topic_loader_makes_disjoint_splits(tmp_path):
    rows = [{"text": f"Matn {i}", "class": "Sport" if i % 4 else "Siyosat"} for i in range(400)]
    folder = tmp_path / "data"
    folder.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), folder / "train-00000-of-00001.parquet")

    files = benchmarks.load_news_topic(tmp_path, seed=1, dev_size=40, subset_size=100)
    by_split = {item.split: item for item in files}
    assert len(by_split) == 3
    test_ids = {row["id"].split(":")[-1] for row in by_split["test"].rows}
    dev_ids = {row["id"].split(":")[-1] for row in by_split["dev"].rows}
    assert len(dev_ids) == 40 and len(test_ids) == 360 and not test_ids & dev_ids
    subset = next(item for item in files if item.split not in ("test", "dev"))
    subset_ids = {row["id"].split(":")[-1] for row in subset.rows}
    assert len(subset_ids) == 100 and subset_ids <= test_ids
    assert by_split["test"].labels == ["Siyosat", "Sport"]


def _part(eval_dir, name="demo", rows=None):
    rows = rows or [{"id": "demo:test:0", "text": "Salom"}, {"id": "demo:test:1", "text": "Xayr"}]
    item = freeze.entry(
        path=f"sets/{name}.test.jsonl",
        set_name=name,
        split="test",
        kind="classification",
        rows=len(rows),
        decontam_fields=["text"],
        source="unit-test",
        language="uz",
    )
    freeze.write_part(eval_dir, name, [(item, rows)])


def test_freeze_writes_manifest_and_refuses_changes(tmp_path):
    eval_dir = tmp_path / "eval-v0.0"
    _part(eval_dir, "one")
    _part(eval_dir, "two")
    manifest = freeze.freeze(eval_dir, "eval-v0.0", metadata={"git_commit": "abc"})

    assert manifest["files_total"] == 2 and manifest["rows_total"] == 4
    stored = json.loads((eval_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    assert stored["tree_sha256"] == manifest["tree_sha256"]
    assert freeze.verify(eval_dir) == []
    assert not (eval_dir / "sets/one.test.jsonl").stat().st_mode & 0o222  # read-only
    assert len(list(read_jsonl(eval_dir / "sets/one.test.jsonl"))) == 2

    with pytest.raises(freeze.FrozenError):
        _part(eval_dir, "three")
    with pytest.raises(freeze.FrozenError):
        freeze.freeze(eval_dir, "eval-v0.0")


def test_verify_reports_a_changed_file(tmp_path):
    eval_dir = tmp_path / "eval-v0.0"
    _part(eval_dir, "one")
    freeze.freeze(eval_dir, "eval-v0.0")
    target = eval_dir / "sets/one.test.jsonl"
    target.chmod(0o644)
    target.write_text('{"id": "demo:test:0", "text": "Boshqa"}\n', encoding="utf-8")
    assert freeze.verify(eval_dir) == ["changed: sets/one.test.jsonl"]


def test_write_part_checks_ids_and_counts(tmp_path):
    rows = [{"id": "x", "text": "a"}, {"id": "x", "text": "b"}]
    with pytest.raises(ValueError, match="duplicate ids"):
        _part(tmp_path / "e", "dup", rows)
