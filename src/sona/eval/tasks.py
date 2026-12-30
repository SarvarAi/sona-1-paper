"""Evaluation tasks: turn frozen eval rows into model requests, and model outputs into metrics.

Each task comes from one entry of an eval config (``configs/eval/*.yaml``), which holds the
prompt wording, the number of examples shown before each question ("shots") and any subset
size, so that prompts are versioned with the config and not hidden in code.

Kinds:

* ``mc``: multiple choice, scored two ways. ``acc_letter``: the options are listed with letters
  after k examples, and the most likely letter wins (the usual MMLU method).
  ``acc_letter_balanced`` is the same, averaged over the right letters, so a model that
  always prefers one letter gets 25%.
  ``acc_cloze``: no examples, each option text is scored as the answer, normalised by its
  length in bytes (a zero-shot method that works better for small models).
* ``classify``: each label word is scored as the answer after k examples; per-byte normalised.
* ``translate`` / ``translit`` / ``summarize``: greedy generation after k examples.
  With ``chat`` in the spec, an instruction-tuned model gets the bare instruction as a user
  message instead, without examples (``chat.instructions``: one wording per direction or
  script, with ``{text}``; ``chat.system``: text in front of it).
* ``perplexity``: bits per UTF-8 byte of held-out text, which compares models with different
  tokenizers fairly.

Shots are drawn per item with a random generator seeded by the item id, so every model sees
exactly the same prompts. When a benchmark has no dev split, shots come from the test split
itself and never include the item being asked.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sona.data.script_norm import normalize_apostrophes
from sona.eval import metrics
from sona.eval.lm import GenerationRequest, LoglikelihoodRequest

LETTERS = "ABCDEFGHIJ"


@dataclass
class Prepared:
    """Requests for one task and the function that scores the model's answers."""

    task: str
    kind: str  # "loglikelihood", "generate" or "rolling"
    requests: list[Any]
    score: Callable[[list[Any]], tuple[dict[str, Any], list[dict[str, Any]]]]
    items: int
    ids_sha256: str


# ---------------------------------------------------------------------------- data helpers


def read_rows(eval_dir: str | Path, relative: str) -> list[dict[str, Any]]:
    with (Path(eval_dir) / relative).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def item_rng(seed: int, task: str, item_id: str) -> random.Random:
    return random.Random(f"{seed}:{task}:{item_id}")


def mmlu_keys(rows: Sequence[dict[str, Any]]) -> list[tuple[str, int]]:
    """``(subject, index within subject)`` of each MMLU row, the same for every translation.

    The Uzbek file lists its rows in another order and records the English position in
    ``meta.native_id`` (``abstract_algebra/test/7``); the English file is in source order."""
    seen: dict[str, int] = defaultdict(int)
    keys = []
    for row in rows:
        native = (row.get("meta") or {}).get("native_id")
        if isinstance(native, str) and native.count("/") == 2:
            subject, _, index = native.split("/")
            keys.append((subject, int(index)))
        else:
            keys.append((row["subject"], seen[row["subject"]]))
            seen[row["subject"]] += 1
    return keys


def stratified_subset(
    rows: Sequence[dict[str, Any]],
    size: int,
    field: str | None,
    seed_key: str,
    keys: Sequence[Any] | None = None,
) -> list[int]:
    """Positions of a ``size``-row sample with each ``field`` value in proportion (largest
    remainder), sorted. With the same ``seed_key``, files whose rows have the same ``keys``
    (default: their positions) give the same rows, whatever their order."""
    if size >= len(rows):
        return list(range(len(rows)))
    keys = list(range(len(rows))) if keys is None else list(keys)
    position_of = {key: position for position, key in enumerate(keys)}
    groups: dict[Any, list[Any]] = defaultdict(list)
    for key in sorted(keys):
        row = rows[position_of[key]]
        groups[row.get(field) if field else None].append(key)
    exact = {key: size * len(members) / len(rows) for key, members in groups.items()}
    counts = {key: int(value) for key, value in exact.items()}
    left = size - sum(counts.values())
    for key in sorted(exact, key=lambda k: (-(exact[k] - counts[k]), str(k)))[:left]:
        counts[key] += 1
    rng = random.Random(f"subset:{seed_key}")
    chosen: list[int] = []
    for value in sorted(groups, key=str):
        chosen += [position_of[key] for key in rng.sample(groups[value], counts[value])]
    return sorted(chosen)


def pick_shots(
    pool: Sequence[dict[str, Any]],
    k: int,
    rng: random.Random,
    exclude_id: str | None = None,
    same: tuple[str, Any] | None = None,
    balance: str | None = None,
    max_words: int | None = None,
    words_field: str = "text",
) -> list[dict[str, Any]]:
    """Choose ``k`` example rows. ``same=(field, value)`` prefers rows with that value (for
    example the same MMLU subject) and fills up from the rest; ``balance`` takes the rows
    round-robin over the values of that field; ``max_words`` skips long rows."""
    if k <= 0:
        return []
    candidates = [r for r in pool if r.get("id") != exclude_id]
    if max_words is not None:
        short = [r for r in candidates if len(str(r.get(words_field, "")).split()) <= max_words]
        candidates = short if len(short) >= k else candidates
    if balance:
        by_value: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for row in candidates:
            by_value[row[balance]].append(row)
        values = sorted(by_value, key=str)
        rng.shuffle(values)
        chosen: list[dict[str, Any]] = []
        queues = {value: rng.sample(by_value[value], len(by_value[value])) for value in values}
        while len(chosen) < k and any(queues.values()):
            for value in values:
                if queues[value] and len(chosen) < k:
                    chosen.append(queues[value].pop())
        rng.shuffle(chosen)
        return chosen
    if same is not None:
        field, value = same
        first = [r for r in candidates if r.get(field) == value]
        if len(first) >= k:
            return rng.sample(first, k)
        rest = [r for r in candidates if r.get(field) != value]
        return rng.sample(first, len(first)) + rng.sample(rest, min(k - len(first), len(rest)))
    return rng.sample(candidates, min(k, len(candidates)))


def truncate_words(text: str, max_words: int | None) -> str:
    if max_words is None:
        return text.strip()
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text.strip()


def utf8_len(text: str) -> int:
    return max(1, len(text.encode("utf-8")))


def argmax(values: Sequence[float]) -> int:
    best = 0
    for index, value in enumerate(values):
        if value > values[best]:
            best = index
    return best


# ---------------------------------------------------------------------------- task kinds


def build_mc(spec: dict, rows: list[dict], pool: list[dict], templates: dict, seed: int):
    t = templates["mc"][spec["lang"]]
    k = spec.get("shots", 0)
    group = spec.get("shot_group")

    def block(row: dict[str, Any], answer: bool) -> str:
        text = t["context"].format(context=row["context"].strip()) if row.get("context") else ""
        text += t["question"].format(question=row["question"].strip())
        for letter, choice in zip(LETTERS, row["choices"], strict=False):
            text += f"{letter}. {str(choice).strip()}\n"
        text += t["answer"]
        return text + (f" {LETTERS[row['answer']]}" if answer else "")

    def cloze_context(row: dict[str, Any]) -> str:
        text = t["context"].format(context=row["context"].strip()) if row.get("context") else ""
        return text + t["question"].format(question=row["question"].strip()) + t["answer"]

    requests: list[LoglikelihoodRequest] = []
    layout: list[tuple[int, int]] = []  # (start, number of choices)
    for row in rows:
        rng = item_rng(seed, spec["name"], row["id"])
        same = (group, row.get(group)) if group else None
        shots = pick_shots(pool, k, rng, exclude_id=row["id"], same=same)
        prompt = t["header"] + "".join(block(s, True) + "\n\n" for s in shots) + block(row, False)
        n = len(row["choices"])
        layout.append((len(requests), n))
        requests += [LoglikelihoodRequest(prompt, f" {LETTERS[i]}") for i in range(n)]
        context = cloze_context(row)
        requests += [LoglikelihoodRequest(context, f" {str(c).strip()}") for c in row["choices"]]

    def score(outputs: list[float]):
        predictions, letter_hits, cloze_hits = [], [], []
        by_subject: dict[str, list[int]] = defaultdict(list)
        for row, (start, n) in zip(rows, layout, strict=True):
            letter_scores = outputs[start : start + n]
            cloze_raw = outputs[start + n : start + 2 * n]
            cloze = [
                value / utf8_len(str(choice))
                for value, choice in zip(cloze_raw, row["choices"], strict=True)
            ]
            letter_pred, cloze_pred = argmax(letter_scores), argmax(cloze)
            letter_hits.append(int(letter_pred == row["answer"]))
            cloze_hits.append(int(cloze_pred == row["answer"]))
            by_subject[str(row.get("subject"))].append(cloze_hits[-1])
            predictions.append(
                {
                    "id": row["id"],
                    "answer": row["answer"],
                    "letter_pred": letter_pred,
                    "cloze_pred": cloze_pred,
                    "letter_scores": [round(v, 4) for v in letter_scores],
                    "cloze_scores": [round(v, 4) for v in cloze_raw],
                    "subject": row.get("subject"),
                }
            )
        letter_counts = Counter(p["letter_pred"] for p in predictions)
        result = {
            "acc_letter": sum(letter_hits) / len(rows),
            "acc_letter_balanced": metrics.balanced_accuracy(
                [p["letter_pred"] for p in predictions], [p["answer"] for p in predictions]
            ),
            "acc_cloze": sum(cloze_hits) / len(rows),
            "letter_pred_share": {
                LETTERS[i]: letter_counts.get(i, 0) / len(rows) for i in range(4)
            },
            "chance": sum(1 / len(r["choices"]) for r in rows) / len(rows),
        }
        return result, predictions

    return requests, score, "loglikelihood"


def build_classify(spec: dict, rows: list[dict], pool: list[dict], templates: dict, seed: int):
    t = spec["template"]
    verbal = spec["labels"]
    labels = list(verbal)
    k = spec.get("shots", 0)

    def block(row: dict[str, Any], answer: bool) -> str:
        text = t["text"].format(text=truncate_words(row["text"], t.get("max_words")))
        text += t["answer"]
        return text + (f" {verbal[row['label']]}" if answer else "")

    def shot_block(row: dict[str, Any]) -> str:
        text = t["text"].format(text=truncate_words(row["text"], t.get("shot_max_words")))
        return text + t["answer"] + f" {verbal[row['label']]}"

    requests: list[LoglikelihoodRequest] = []
    for row in rows:
        rng = item_rng(seed, spec["name"], row["id"])
        shots = pick_shots(pool, k, rng, exclude_id=row["id"], balance="label")
        prompt = t["header"] + "".join(shot_block(s) + "\n\n" for s in shots) + block(row, False)
        requests += [LoglikelihoodRequest(prompt, f" {verbal[label]}") for label in labels]

    def score(outputs: list[float]):
        predictions = []
        raw_preds, norm_preds = [], []
        n = len(labels)
        for index, row in enumerate(rows):
            values = outputs[index * n : (index + 1) * n]
            normed = [v / utf8_len(verbal[label]) for v, label in zip(values, labels, strict=True)]
            raw_preds.append(labels[argmax(values)])
            norm_preds.append(labels[argmax(normed)])
            predictions.append(
                {
                    "id": row["id"],
                    "label": row["label"],
                    "pred": norm_preds[-1],
                    "pred_raw": raw_preds[-1],
                    "scores": [round(v, 4) for v in values],
                    "lang": (row.get("meta") or {}).get("lang"),
                }
            )
        references = [row["label"] for row in rows]
        result: dict[str, Any] = {
            "acc": metrics.accuracy(norm_preds, references),
            "macro_f1": metrics.macro_f1(norm_preds, references),
            "acc_raw": metrics.accuracy(raw_preds, references),
            "macro_f1_raw": metrics.macro_f1(raw_preds, references),
            "pred_share": {label: norm_preds.count(label) / len(rows) for label in labels},
        }
        if spec.get("fraud_metrics"):
            result["fraud"] = metrics.fraud_metrics(norm_preds, references)
            by_lang: dict[str, list[int]] = defaultdict(list)
            for position, p in enumerate(predictions):
                by_lang[str(p["lang"])].append(position)
            result["fraud_by_lang"] = {
                lang: metrics.fraud_metrics(
                    [norm_preds[i] for i in members], [references[i] for i in members]
                )
                for lang, members in sorted(by_lang.items())
            }
        return result, predictions

    return requests, score, "loglikelihood"


def _uz(text: str) -> str:
    return normalize_apostrophes(text, style="ascii")


def _kept(item: str, hypothesis: str, lang: str) -> bool:
    """A name or number from the T2 ``keep`` list appears in the output (spaces and Uzbek
    apostrophes normalised; numbers compared by their digits)."""

    def norm(text: str) -> str:
        text = _uz(text) if lang == "uz" else text
        return re.sub(r"\s+", " ", text.replace(" ", " ").replace(" ", " ")).lower()

    if norm(item) in norm(hypothesis):
        return True
    digits = re.sub(r"\D", "", item)
    if digits and re.fullmatch(r"[\d\s.,:/%+-]+", item):
        return metrics.number_preservation([item], [hypothesis]) == 1.0
    return False


def chat_request(spec: dict, key: str, text: str) -> GenerationRequest:
    """The zero-shot chat request of a generation task: instruction ``key`` filled with text."""
    chat = spec["chat"]
    template = chat["instructions"][key]
    if template.count("{text}") != 1:
        raise ValueError(f"{spec['name']}: instruction {key!r} must hold {{text}} exactly once")
    message = template.replace("{text}", text.strip())
    if chat.get("system"):
        message = chat["system"].strip() + "\n\n" + message
    return GenerationRequest(message, spec["max_new_tokens"], (), chat=True)


def build_translate(spec: dict, rows: list[dict], pool: list[dict], templates: dict, seed: int):
    names = templates["lang_names"]
    k = spec.get("shots", 0)
    directions = [tuple(d) for d in spec["directions"]]
    requests: list[GenerationRequest] = []
    layout: list[tuple[tuple[str, str], dict[str, Any]]] = []
    for source, target in directions:
        for row in rows:
            if spec.get("chat"):
                requests.append(chat_request(spec, f"{source}-{target}", row[source]))
                layout.append(((source, target), row))
                continue
            rng = item_rng(seed, f"{spec['name']}:{source}-{target}", row["id"])
            shots = pick_shots(
                pool,
                k,
                rng,
                exclude_id=row["id"],
                max_words=spec.get("shot_max_words"),
                words_field=source,
            )
            prompt = "".join(
                f"{names[source]}: {s[source].strip()}\n{names[target]}: {s[target].strip()}\n\n"
                for s in shots
            )
            prompt += f"{names[source]}: {row[source].strip()}\n{names[target]}:"
            requests.append(GenerationRequest(prompt, spec["max_new_tokens"], ("\n",)))
            layout.append(((source, target), row))

    def score(outputs: list[str]):
        predictions = []
        grouped: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
        for ((source, target), row), output in zip(layout, outputs, strict=True):
            key = f"{source}-{target}"
            grouped[key]["hyp"].append(output)
            grouped[key]["ref"].append(row[target])
            grouped[key]["src"].append(row[source])
            keep = [item[target] for item in row.get("keep") or []]
            grouped[key]["keep"].append([_kept(item, output, target) for item in keep])
            predictions.append({"id": row["id"], "direction": key, "output": output})
        result: dict[str, Any] = {}
        for key, values in grouped.items():
            target = key.split("-")[1]
            kept = [flag for flags in values["keep"] for flag in flags]
            result[key] = {
                "chrf_pp": metrics.chrf_pp(values["hyp"], values["ref"], lang=target),
                "bleu": metrics.bleu(values["hyp"], values["ref"], lang=target),
                "number_preservation": metrics.number_preservation(values["src"], values["hyp"]),
                "empty_outputs": sum(1 for h in values["hyp"] if not h.strip()),
            }
            if kept:
                result[key]["keep_rate"] = sum(kept) / len(kept)
                result[key]["keep_items"] = len(kept)
        return result, predictions

    return requests, score, "generate"


def build_translit(spec: dict, rows: list[dict], pool: list[dict], templates: dict, seed: int):
    names = spec["names"]
    k = spec.get("shots", 0)
    directions = [tuple(d) for d in spec["directions"]]
    requests: list[GenerationRequest] = []
    layout: list[tuple[str, str, dict[str, Any]]] = []
    for source, target in directions:
        for row in rows:
            if spec.get("chat"):
                requests.append(chat_request(spec, f"{source}-{target}", row[source]))
                layout.append((source, target, row))
                continue
            rng = item_rng(seed, f"{spec['name']}:{source}-{target}", row["id"])
            shots = pick_shots(pool, k, rng, exclude_id=row["id"])
            prompt = "".join(
                f"{names[source]}: {s[source].strip()}\n{names[target]}: {s[target].strip()}\n\n"
                for s in shots
            )
            prompt += f"{names[source]}: {row[source].strip()}\n{names[target]}:"
            requests.append(GenerationRequest(prompt, spec["max_new_tokens"], ("\n",)))
            layout.append((source, target, row))

    def score(outputs: list[str]):
        predictions = []
        grouped: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for (source, target, row), output in zip(layout, outputs, strict=True):
            key = f"{source}-{target}"
            hyp, ref = output, row[target].strip()
            if target == "latin":
                hyp, ref = _uz(hyp), _uz(ref)
            grouped[key]["hyp"].append(hyp)
            grouped[key]["ref"].append(ref)
            if (row.get("meta") or {}).get("edge"):
                grouped[key]["edge_hyp"].append(hyp)
                grouped[key]["edge_ref"].append(ref)
            predictions.append({"id": row["id"], "direction": key, "output": output})
        result = {}
        for key, values in grouped.items():
            result[key] = {
                "cer": metrics.character_error_rate(values["hyp"], values["ref"]),
                "cer_edge_cases": metrics.character_error_rate(
                    values["edge_hyp"], values["edge_ref"]
                ),
                "exact": metrics.accuracy(values["hyp"], values["ref"]),
            }
        return result, predictions

    return requests, score, "generate"


def _first_sentence(text: str) -> str:
    match = re.search(r"(.+?[.!?])(\s|$)", text.strip(), flags=re.S)
    return match.group(1) if match else text.strip()


def build_summarize(spec: dict, rows: list[dict], pool: list[dict], templates: dict, seed: int):
    k = spec.get("shots", 0)
    requests: list[GenerationRequest] = []
    for row in rows:
        if spec.get("chat"):
            body = truncate_words(row["body"], spec.get("max_words"))
            requests.append(chat_request(spec, row.get("script", "latin"), body))
            continue
        t = spec["template"][row.get("script", "latin")]
        rng = item_rng(seed, spec["name"], row["id"])
        same_script = [r for r in pool if r.get("script") == row.get("script")] or pool
        shots = pick_shots(same_script, k, rng, exclude_id=row["id"])
        prompt = t["header"]
        for shot in shots:
            body = truncate_words(shot["body"], spec.get("shot_max_words"))
            prompt += t["article"].format(body=body) + t["summary"] + f" {shot['lead'].strip()}\n\n"
        prompt += t["article"].format(body=truncate_words(row["body"], spec.get("max_words")))
        prompt += t["summary"]
        requests.append(GenerationRequest(prompt, spec["max_new_tokens"], ("\n",)))

    def score(outputs: list[str]):
        predictions = []
        by_script: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
        for row, output in zip(rows, outputs, strict=True):
            script = row.get("script", "latin")
            for key in (script, "all"):
                by_script[key]["hyp"].append(_uz(output))
                by_script[key]["ref"].append(_uz(row["lead"]))
                by_script[key]["base"].append(_uz(_first_sentence(row["body"])))
                by_script[key]["ratio"].append(
                    len(output.split()) / max(1, len(row["lead"].split()))
                )
            predictions.append({"id": row["id"], "script": script, "output": output})
        result = {}
        for key, values in by_script.items():
            ratios = values["ratio"]
            result[key] = {
                "rouge_l": metrics.rouge_l(values["hyp"], values["ref"]),
                "rouge_l_first_sentence_baseline": metrics.rouge_l(values["base"], values["ref"]),
                "length_ratio_mean": sum(ratios) / len(ratios),
                "empty_outputs": sum(1 for h in values["hyp"] if not h.strip()),
                "items": len(values["hyp"]),
            }
        return result, predictions

    return requests, score, "generate"


def build_perplexity(spec: dict, rows: list[dict], pool: list[dict], templates: dict, seed: int):
    requests = [row["text"] for row in rows]

    def score(outputs: list[float]):
        groups: dict[str, list[tuple[float, int]]] = defaultdict(list)
        predictions = []
        for row, nll in zip(rows, outputs, strict=True):
            size = len(row["text"].encode("utf-8"))
            groups[row["group"]].append((nll, size))
            predictions.append({"id": row["id"], "group": row["group"], "nll": round(nll, 4)})
        result = {}
        for group, values in sorted(groups.items()):
            total_nll = sum(v for v, _ in values)
            total_bytes = sum(b for _, b in values)
            result[group] = {
                "bits_per_byte": metrics.bits_per_byte(total_nll, total_bytes),
                "texts": len(values),
                "bytes": total_bytes,
            }
        return result, predictions

    return requests, score, "rolling"


BUILDERS = {
    "mc": build_mc,
    "classify": build_classify,
    "translate": build_translate,
    "translit": build_translit,
    "summarize": build_summarize,
    "perplexity": build_perplexity,
}


def prepare(
    spec: dict[str, Any],
    eval_dir: str | Path,
    templates: dict[str, Any],
    seed: int,
    limit: int | None = None,
) -> Prepared:
    """Load a task's rows (and shot pool), apply its subset and build the requests."""
    rows = read_rows(eval_dir, spec["test"])
    if spec.get("subset"):
        keys = mmlu_keys(rows) if spec.get("pair_by") == "mmlu_native_id" else None
        positions = stratified_subset(
            rows,
            spec["subset"],
            spec.get("stratify"),
            spec.get("sample_key", spec["name"]),
            keys=keys,
        )
        rows = [rows[p] for p in positions]
    if limit is not None:
        rows = rows[:limit]
    shots_from = spec.get("shots_from")
    if shots_from in (None, "test"):
        pool = read_rows(eval_dir, spec["test"]) if shots_from == "test" else []
    else:
        pool = read_rows(eval_dir, shots_from)
    requests, score, kind = BUILDERS[spec["kind"]](spec, rows, pool, templates, seed)
    digest = hashlib.sha256("\n".join(str(r["id"]) for r in rows).encode()).hexdigest()
    return Prepared(spec["name"], kind, requests, score, len(rows), digest)


def nan_to_none(value: Any) -> Any:
    """JSON has no NaN: replace it with null, recursively."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: nan_to_none(v) for k, v in value.items()}
    if isinstance(value, list):
        return [nan_to_none(v) for v in value]
    return value
