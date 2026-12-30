"""Tests for batching in sona.eval.lm: out-of-memory batches are split and retried."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sona.eval.lm import HFCausalLM, ModelStats


class FakeOutOfMemory(RuntimeError):
    pass


def fake_lm() -> HFCausalLM:
    """An HFCausalLM shell with no model: enough for the batching helpers."""
    lm = object.__new__(HFCausalLM)
    lm.torch = SimpleNamespace(OutOfMemoryError=FakeOutOfMemory)
    lm.input_device = SimpleNamespace(type="cpu")
    lm.stats = ModelStats()
    lm.max_batch_size = 64
    return lm


def test_each_batch_splits_until_batches_fit() -> None:
    lm = fake_lm()
    done: list[list[int]] = []

    def run(batch: list[int]) -> None:
        if len(batch) > 2:
            raise FakeOutOfMemory
        done.append(batch)

    lm._each_batch([[0, 1, 2, 3, 4, 5, 6], [7, 8]], run)
    assert sorted(i for batch in done for i in batch) == list(range(9))
    assert all(len(batch) <= 2 for batch in done)
    assert done[-1] == [7, 8]  # later batches keep their order after the split ones
    assert lm.stats.oom_splits == 3  # 7 -> 3 + 4, then 3 -> 1 + 2 and 4 -> 2 + 2


def test_each_batch_raises_when_one_item_does_not_fit() -> None:
    lm = fake_lm()

    def run(batch: list[int]) -> None:
        raise FakeOutOfMemory

    with pytest.raises(FakeOutOfMemory):
        lm._each_batch([[0, 1]], run)


def test_batches_respect_token_budget_and_batch_size() -> None:
    lm = fake_lm()
    lm.max_batch_size = 2
    batches = lm._batches([10, 50, 30, 20, 40], budget=100)
    assert sorted(i for batch in batches for i in batch) == [0, 1, 2, 3, 4]
    assert all(len(batch) <= 2 for batch in batches)
    lengths = [10, 50, 30, 20, 40]
    assert all(max(lengths[i] for i in batch) * len(batch) <= 100 for batch in batches)
