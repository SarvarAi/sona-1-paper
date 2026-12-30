"""Run the tasks of an eval config against one model and write results and predictions.

Results are written after every task, so a session that ends early keeps what it finished,
and a rerun can skip tasks that are already done (``resume=True``).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from sona.eval.lm import LanguageModel
from sona.eval.tasks import nan_to_none, prepare
from sona.utils.io import load_yaml, write_json, write_jsonl
from sona.utils.logging import get_logger

log = get_logger("sona.eval.runner")


def load_eval_config(path: str | Path) -> dict[str, Any]:
    """Read an eval config. ``extends: <file in the same folder>`` takes every setting the
    config does not give from that file and puts ``extra_tasks`` after its tasks, so a later
    run asks exactly the same questions as the earlier one. ``chat_system_file`` (a path from
    the repository root) is read into the ``chat.system`` of every chat task."""
    path = Path(path)
    config = load_yaml(path)
    if config.get("extends"):
        base = load_yaml(path.parent / config["extends"])
        config = {**base, **config, "tasks": [*base["tasks"], *config.get("extra_tasks", [])]}
    names = [task["name"] for task in config["tasks"]]
    if len(names) != len(set(names)):
        raise ValueError(f"{path}: a task name is used twice")
    if config.get("chat_system_file"):
        root = path.resolve().parents[2]
        system = load_yaml(root / config["chat_system_file"])["text"].strip()
        for task in config["tasks"]:
            if task.get("chat"):
                task["chat"] = {"system": system, **task["chat"]}
    return config


def run_tasks(
    lm: LanguageModel,
    config: dict[str, Any],
    eval_dir: str | Path,
    out_dir: str | Path,
    header: dict[str, Any],
    task_names: list[str] | None = None,
    limit: int | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run every task (or ``task_names``) and return the results document."""
    out_dir = Path(out_dir)
    results_path = out_dir / "results.json"
    document: dict[str, Any] = {**header, "limit": limit, "tasks": {}}
    if resume and results_path.exists():
        document["tasks"] = json.loads(results_path.read_text(encoding="utf-8")).get("tasks", {})
    for spec in config["tasks"]:
        name = spec["name"]
        if task_names and name not in task_names:
            continue
        if spec.get("only") and header.get("model", {}).get("name") not in spec["only"]:
            continue
        if name in document["tasks"]:
            log.info("%s: already done, skipped", name)
            continue
        prepared = prepare(spec, eval_dir, config["templates"], config["seed"], limit)
        log.info("%s: %d items, %d requests", name, prepared.items, len(prepared.requests))
        started = time.time()
        if prepared.kind == "loglikelihood":
            outputs: list[Any] = lm.loglikelihood(prepared.requests)
        elif prepared.kind == "generate":
            outputs = lm.generate(prepared.requests)
        else:
            outputs = lm.rolling_nll(prepared.requests)
        seconds = time.time() - started
        task_metrics, predictions = prepared.score(outputs)
        write_jsonl(out_dir / "predictions" / f"{name}.jsonl", predictions)
        document["tasks"][name] = {
            "kind": spec["kind"],
            "items": prepared.items,
            "requests": len(prepared.requests),
            "ids_sha256": prepared.ids_sha256,
            "seconds": round(seconds, 1),
            "metrics": nan_to_none(task_metrics),
        }
        stats = getattr(lm, "stats", None)
        if stats is not None:
            document["model_stats"] = {
                "forward_tokens": stats.forward_tokens,
                "generated_tokens": stats.generated_tokens,
                "truncated_requests": stats.truncated_requests,
                "seconds": {k: round(v, 1) for k, v in stats.seconds.items()},
                "notes": stats.notes,
            }
        write_json(results_path, document)
        log.info("%s: done in %.0f s: %s", name, seconds, _brief(task_metrics))
    return document


def _brief(task_metrics: dict[str, Any]) -> str:
    """A one-line summary of the headline numbers for the log."""
    parts = []
    for key, value in task_metrics.items():
        if isinstance(value, float):
            parts.append(f"{key}={value:.4f}")
        elif isinstance(value, dict):
            inner = {k: v for k, v in value.items() if isinstance(v, float)}
            first = list(inner.items())[:2]
            if first:
                parts.append(f"{key}(" + ", ".join(f"{k}={v:.4f}" for k, v in first) + ")")
    return "; ".join(parts)[:400]
