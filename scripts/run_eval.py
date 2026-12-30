"""Score models on the public benchmarks of the paper.

    python scripts/run_eval.py --model gemma-3-1b-pt [--limit 8] [--tasks uzlib,flores200]

Reads ``configs/eval.yaml``, checks the test files against their frozen manifest (build them
first with ``scripts/build_benchmarks.py``) and writes, for each model,
``runs/<run_id>/<model>/results.json`` (scores and run details) and
``runs/<run_id>/<model>/predictions/<task>.jsonl`` (every answer). Needs a GPU for the full
run; ``--limit`` runs a few items per task anywhere.
"""

from __future__ import annotations

import argparse
import gc
import platform
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401  (must run before the sona imports)
from sona.eval.freeze import verify
from sona.eval.runner import load_eval_config, run_tasks
from sona.utils.io import load_yaml, sha256_file
from sona.utils.logging import get_logger
from sona.utils.seeds import set_seed
from sona.utils.versioning import run_metadata

log = get_logger("run_eval")

#: Texts for the start-up checks: one Uzbek Latin, one Cyrillic, one Russian, one English.
CHECK_TEXTS = [
    "Toshkent shahrida yangi maktab ochildi. Unda 1200 nafar oʻquvchi taʼlim oladi.",
    "Самарқанд вилоятида баҳорги экиш ишлари бошланди.",
    "В Ташкенте открылась новая библиотека для детей и подростков.",
    "The committee will publish its final report next spring.",
]


def model_files(model: dict) -> str:
    """The hub repository, or a download without ``ignore_files`` (for example a LoRA adapter
    lying next to merged weights, which transformers would apply a second time)."""
    if not model.get("ignore_files"):
        return model["repo"]
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model["repo"], revision=model["revision"], ignore_patterns=model["ignore_files"]
    )


def load_model(model: dict, path: str, config: dict, device: str | None):
    """Load a model; on non-finite logits retry in float16 -> autocast_float16 -> float32."""
    from sona.eval.lm import HFCausalLM

    settings = config.get("model_defaults", {}) | model.get("settings", {})

    def build(dtype: str) -> HFCausalLM:
        return HFCausalLM(
            name=model["name"],
            path=path,
            revision=None if Path(path).exists() else model.get("revision"),
            dtype=dtype,
            device=device,
            trust_remote_code=model.get("trust_remote_code", False),
            device_map=model.get("device_map"),
            **settings,
        )

    chain = ["float16", "autocast_float16", "float32"]
    dtype = model.get("dtype", "float16")
    lm = build(dtype)
    while dtype in chain[:-1] and not all(lm.check_numerics(text) for text in CHECK_TEXTS):
        following = chain[chain.index(dtype) + 1]
        log.warning("%s: non-finite logits in %s, reloading in %s", model["name"], dtype, following)
        del lm
        lm = build(following)
        lm.stats.notes.append(f"{dtype} gave non-finite logits; ran in {following}")
        dtype = following
    return lm


def environment() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        import transformers

        info["torch"] = torch.__version__
        info["transformers"] = transformers.__version__
        if torch.cuda.is_available():
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        pass
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/eval.yaml"))
    parser.add_argument("--model", action="append", help="model name from the config")
    parser.add_argument("--all", action="store_true", help="every model in the config")
    parser.add_argument("--out", type=Path, help="default: runs/<run_id>")
    parser.add_argument("--tasks", help="comma-separated task names (default: all)")
    parser.add_argument("--limit", type=int, help="items per task (quick checks)")
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--resume", action="store_true", help="skip tasks already in results")
    args = parser.parse_args()

    config = load_eval_config(args.config)
    eval_dir = Path(config["eval_dir"])
    if not (eval_dir / "MANIFEST.json").exists():
        raise SystemExit(f"{eval_dir} not found: run scripts/build_benchmarks.py first")
    problems = verify(eval_dir)
    if problems:
        for problem in problems[:20]:
            log.error("test set check: %s", problem)
        raise SystemExit(f"{eval_dir} does not match its frozen manifest")

    models = config["models"]
    if not args.all:
        wanted = set(args.model or [])
        unknown = wanted - {m["name"] for m in models}
        if unknown or not wanted:
            raise SystemExit(f"name models with --model (unknown: {sorted(unknown)}) or --all")
        models = [m for m in models if m["name"] in wanted]
    out_root = args.out or Path("runs") / config["run_id"]
    task_names = args.tasks.split(",") if args.tasks else None

    metadata = run_metadata(config, config_path=args.config, seed=config["seed"])
    metadata["config_sha256"] = sha256_file(args.config)
    manifest = load_yaml(eval_dir / "MANIFEST.json")
    metadata["eval"] = {"version": manifest["version"], "tree_sha256": manifest["tree_sha256"]}
    metadata["environment"] = environment()

    failures = 0
    for model in models:
        set_seed(config["seed"])
        started = time.time()
        log.info("=== %s (%s)", model["name"], model["repo"])
        try:
            lm = load_model(model, model_files(model), config, args.device)
            padding = lm.check_padding(CHECK_TEXTS, tolerance=model.get("padding_tolerance", 0.05))
            header = {
                "run_id": config["run_id"],
                "model": {
                    **{k: v for k, v in model.items() if k != "settings"},
                    "parameters": lm.parameters,
                    "dtype_used": lm.dtype_name,
                    "padding_check": padding,
                    "batch_tokens": lm.batch_tokens,
                },
                "metadata": metadata,
            }
            run_tasks(
                lm,
                config,
                eval_dir,
                out_root / model["name"],
                header,
                task_names=task_names,
                limit=args.limit,
                resume=args.resume,
            )
            log.info("=== %s finished in %.1f min", model["name"], (time.time() - started) / 60)
            del lm
        except Exception:  # one broken model must not stop the others; it is logged
            failures += 1
            log.exception("=== %s FAILED", model["name"])
        gc.collect()
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
            sys.modules["torch"].cuda.empty_cache()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
