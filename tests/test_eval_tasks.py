"""Tests for the eval tasks, the runner and the model-independent parts of the LM wrapper."""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

import pytest

from sona.eval import tasks
from sona.eval.lm import (
    TEXT_FILTERS,
    GenerationRequest,
    LoglikelihoodRequest,
    apostrophes_to_apst,
    chat_prompt,
    cut_at_stop,
    split_context,
)
from sona.eval.runner import load_eval_config, run_tasks

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "eval.yaml"
EVAL_DIR = ROOT / "data" / "eval" / "eval-v1.0-public"


def write_rows(folder: Path, name: str, rows: list[dict]) -> str:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return name


class FakeLM:
    """Scores continuations with a rule, generates with a rule, NLL = 1 bit per byte."""

    name = "fake"

    def __init__(self, prefer=None, answer=None):
        self.prefer = prefer or (lambda context, continuation: 0.0)
        self.answer = answer or (lambda prompt: "")
        self.seen: list = []

    def loglikelihood(self, requests):
        self.seen += list(requests)
        return [self.prefer(r.context, r.continuation) for r in requests]

    def generate(self, requests):
        self.seen += list(requests)
        return [self.answer(r.prompt) for r in requests]

    def rolling_nll(self, texts):
        return [len(t.encode("utf-8")) * math.log(2) for t in texts]


MC_TEMPLATES = {
    "mc": {
        "uz": {
            "header": "Testlar.\n\n",
            "context": "Matn: {context}\n",
            "question": "Savol: {question}\n",
            "answer": "Javob:",
        }
    },
    "lang_names": {"en": "English", "uz": "Uzbek", "ru": "Russian"},
}


def mc_rows(n: int, prefix: str) -> list[dict]:
    return [
        {
            "id": f"{prefix}:{i}",
            "question": f"{i} + 1 nechaga teng?",
            "choices": [str(i), str(i + 1), "nol", "bilmayman"],
            "answer": 1,
            "subject": "math" if i % 2 else "logic",
            "context": None,
        }
        for i in range(n)
    ]


def test_split_context_and_cut_at_stop():
    assert split_context("Javob: ", "A") == ("Javob:", " A")
    assert cut_at_stop(" Salom dunyo\nKeyingi", ("\n",)) == "Salom dunyo"
    assert cut_at_stop("abc", ()) == "abc"


def test_stratified_subset_is_proportional_and_repeatable():
    rows = [{"subject": "a"}] * 60 + [{"subject": "b"}] * 30 + [{"subject": "c"}] * 10
    first = tasks.stratified_subset(rows, 10, "subject", "key")
    assert first == tasks.stratified_subset(rows, 10, "subject", "key")
    counts = [sum(1 for p in first if rows[p]["subject"] == s) for s in "abc"]
    assert counts == [6, 3, 1]
    assert tasks.stratified_subset(rows, 500, "subject", "key") == list(range(100))


def test_pick_shots_excludes_item_prefers_group_and_balances():
    pool = [{"id": str(i), "subject": "x" if i < 3 else "y", "label": i % 2} for i in range(10)]
    rng = random.Random(1)
    shots = tasks.pick_shots(pool, 4, rng, exclude_id="0", same=("subject", "x"))
    ids = [s["id"] for s in shots]
    assert "0" not in ids and {"1", "2"} <= set(ids) and len(ids) == 4
    balanced = tasks.pick_shots(pool, 4, random.Random(2), balance="label")
    assert sorted(s["label"] for s in balanced) == [0, 0, 1, 1]


def test_mc_letter_and_cloze_scoring(tmp_path):
    test = write_rows(tmp_path, "mc.test.jsonl", mc_rows(6, "t"))
    dev = write_rows(tmp_path, "mc.dev.jsonl", mc_rows(5, "d"))
    spec = {
        "name": "toy",
        "kind": "mc",
        "lang": "uz",
        "test": test,
        "shots": 2,
        "shots_from": dev,
        "shot_group": "subject",
    }
    prepared = tasks.prepare(spec, tmp_path, MC_TEMPLATES, seed=1)
    assert prepared.items == 6 and len(prepared.requests) == 6 * 8
    letter_request = prepared.requests[0]
    assert letter_request.context.startswith("Testlar.\n\nSavol:")
    assert letter_request.context.endswith("D. bilmayman\nJavob:")
    assert letter_request.context.count("Javob: B") == 2  # two solved examples

    def prefer(context, continuation):
        if context.startswith("Testlar."):  # letter prompt: always picks " B" (correct)
            return 0.0 if continuation == " B" else -5.0
        return -len(continuation.encode())  # cloze: shortest option, wrong unless "i+1"

    lm = FakeLM(prefer=prefer)
    result, predictions = prepared.score(lm.loglikelihood(prepared.requests))
    assert result["acc_letter"] == 1.0
    assert result["acc_letter_balanced"] == 1.0
    assert result["letter_pred_share"]["B"] == 1.0
    assert 0.0 <= result["acc_cloze"] < 1.0
    assert len(predictions) == 6 and predictions[0]["answer"] == 1


def test_classification_with_fraud_metrics(tmp_path):
    labels = ["fraud", "suspicious", "safe"]
    rows = [
        {"id": f"s{i}", "text": f"xabar {i}", "label": labels[i % 3], "meta": {"lang": "uz"}}
        for i in range(9)
    ]
    test = write_rows(tmp_path, "sms.test.jsonl", rows)
    spec = {
        "name": "sms",
        "kind": "classify",
        "test": test,
        "shots": 3,
        "shots_from": test,
        "fraud_metrics": True,
        "template": {"header": "", "text": "Xabar: {text}\n", "answer": "Baho:"},
        "labels": {"fraud": "firibgarlik", "suspicious": "shubhali", "safe": "xavfsiz"},
    }
    prepared = tasks.prepare(spec, tmp_path, {}, seed=3)
    assert len(prepared.requests) == 27
    for request in prepared.requests[:3]:
        # the item itself is never one of its own examples
        assert request.context.count("Xabar: xabar 0\n") == 1

    def prefer(context, continuation):
        return 0.0 if continuation == " xavfsiz" else -3.0

    result, _ = prepared.score(FakeLM(prefer).loglikelihood(prepared.requests))
    assert result["acc"] == pytest.approx(1 / 3)
    assert result["fraud"]["safe_false_positive_rate"] == 0.0
    assert result["fraud"]["fraud_recall"] == 0.0
    assert set(result["fraud_by_lang"]) == {"uz"}


def test_translation_prompt_metrics_and_keep_rate(tmp_path):
    rows = [
        {
            "id": "a",
            "ru": "Цена 1 500 сум.",
            "uz": "Narxi 1 500 soʻm.",
            "keep": [{"ru": "1 500", "uz": "1 500"}],
        },
        {
            "id": "b",
            "ru": "Азиз пришёл.",
            "uz": "Aziz keldi.",
            "keep": [{"ru": "Азиз", "uz": "Aziz"}],
        },
    ]
    test = write_rows(tmp_path, "t2.test.jsonl", rows)
    spec = {
        "name": "t2",
        "kind": "translate",
        "test": test,
        "shots": 1,
        "shots_from": test,
        "directions": [["ru", "uz"]],
        "max_new_tokens": 50,
    }
    prepared = tasks.prepare(spec, tmp_path, MC_TEMPLATES, seed=0)
    first = prepared.requests[0]
    assert isinstance(first, GenerationRequest)
    assert first.prompt.endswith("Russian: Цена 1 500 сум.\nUzbek:")
    assert first.prompt.startswith("Russian: Азиз пришёл.\nUzbek: Aziz keldi.\n\n")
    answers = {"Цена 1 500 сум.": "Narxi 1500 so'm.", "Азиз пришёл.": "Keldi."}

    def answer(prompt):
        return answers[prompt.rsplit("Russian: ", 1)[1].split("\n")[0]]

    result, predictions = prepared.score(FakeLM(answer=answer).generate(prepared.requests))
    scores = result["ru-uz"]
    assert scores["keep_rate"] == 0.5  # the number survives, the name is dropped
    assert scores["number_preservation"] == 1.0
    assert 0 < scores["chrf_pp"] < 100
    assert predictions[0]["direction"] == "ru-uz"


def test_translit_and_summary_scoring(tmp_path):
    translit = write_rows(
        tmp_path,
        "t4.jsonl",
        [
            {"id": "x", "cyrillic": "Ўзбекистон", "latin": "Oʻzbekiston", "meta": {"edge": []}},
            {"id": "y", "cyrillic": "шаҳар", "latin": "shahar", "meta": {"edge": ["h"]}},
        ],
    )
    spec = {
        "name": "t4",
        "kind": "translit",
        "test": translit,
        "shots": 1,
        "shots_from": translit,
        "names": {"cyrillic": "Kirill", "latin": "Lotin"},
        "directions": [["cyrillic", "latin"]],
        "max_new_tokens": 20,
    }
    prepared = tasks.prepare(spec, tmp_path, {}, seed=0)
    outputs = ["O'zbekiston", "shaxar"]  # ASCII apostrophe is fine; x for h is an error
    result, _ = prepared.score(outputs)
    assert result["cyrillic-latin"]["cer"] == pytest.approx(1 / 17)
    assert result["cyrillic-latin"]["cer_edge_cases"] == pytest.approx(1 / 6)

    summ = write_rows(
        tmp_path,
        "t3.jsonl",
        [
            {
                "id": "s",
                "lead": "Toshkentda maktab ochildi.",
                "body": "Bugun Toshkentda yangi maktab ochildi. Unda 500 oʻquvchi oʻqiydi.",
                "script": "latin",
            },
        ],
    )
    spec = {
        "name": "t3",
        "kind": "summarize",
        "test": summ,
        "shots": 0,
        "max_words": 400,
        "max_new_tokens": 60,
        "template": {
            "latin": {"header": "", "article": "Maqola: {body}\n", "summary": "Qisqacha:"}
        },
    }
    prepared = tasks.prepare(spec, tmp_path, {}, seed=0)
    assert prepared.requests[0].prompt.endswith("oʻqiydi.\nQisqacha:")
    result, _ = prepared.score(["Toshkentda maktab ochildi."])
    assert result["all"]["rouge_l"] == 1.0
    assert result["latin"]["rouge_l_first_sentence_baseline"] < 1.0


def test_perplexity_and_runner_resume(tmp_path):
    texts = [
        {"id": "p1", "text": "Salom dunyo", "group": "uz_latin"},
        {"id": "p2", "text": "Привет", "group": "ru"},
    ]
    write_rows(tmp_path, "lm.jsonl", texts)
    config = {
        "seed": 0,
        "templates": {},
        "tasks": [{"name": "perplexity", "kind": "perplexity", "test": "lm.jsonl"}],
    }
    out = tmp_path / "out"
    document = run_tasks(FakeLM(), config, tmp_path, out, header={"run_id": "toy"})
    metrics = document["tasks"]["perplexity"]["metrics"]
    assert metrics["uz_latin"]["bits_per_byte"] == pytest.approx(1.0)
    assert metrics["ru"]["bytes"] == len("Привет".encode())
    assert (out / "predictions" / "perplexity.jsonl").exists()
    saved = json.loads((out / "results.json").read_text())
    assert saved["run_id"] == "toy" and saved["tasks"]["perplexity"]["items"] == 2

    lm = FakeLM()
    run_tasks(lm, config, tmp_path, out, header={"run_id": "toy"}, resume=True)
    assert lm.seen == []  # nothing ran again


def test_nan_to_none():
    assert tasks.nan_to_none({"a": [float("nan"), 1.0]}) == {"a": [None, 1.0]}


@pytest.mark.skipif(not EVAL_DIR.exists(), reason="frozen eval set not on this machine")
def test_every_task_builds():
    config = load_eval_config(CONFIG)
    names = [spec["name"] for spec in config["tasks"]]
    assert len(names) == len(set(names))
    for spec in config["tasks"]:
        prepared = tasks.prepare(spec, EVAL_DIR, config["templates"], config["seed"], limit=3)
        assert prepared.items == 3 and prepared.requests, spec["name"]
        first = prepared.requests[0]
        text = (
            first if isinstance(first, str) else getattr(first, "prompt", None) or (first.context)
        )
        assert not re.search(r"\{(text|question|context|body)\}", text), spec["name"]
        if isinstance(first, LoglikelihoodRequest):
            assert first.continuation.startswith(" ")


@pytest.mark.skipif(not EVAL_DIR.exists(), reason="frozen eval set not on this machine")
def test_mmlu_uz_and_en_subsets_are_the_same_questions():
    config = load_eval_config(CONFIG)
    specs = {spec["name"]: spec for spec in config["tasks"]}
    uz = tasks.read_rows(EVAL_DIR, specs["mmlu_uz"]["test"])
    en = tasks.read_rows(EVAL_DIR, specs["mmlu_en"]["test"])
    keys_uz, keys_en = tasks.mmlu_keys(uz), tasks.mmlu_keys(en)
    assert sorted(keys_uz) == sorted(keys_en)
    pick_uz = tasks.stratified_subset(uz, 2000, "subject", "mmlu", keys=keys_uz)
    pick_en = tasks.stratified_subset(en, 2000, "subject", "mmlu", keys=keys_en)
    assert sorted(keys_uz[p] for p in pick_uz) == sorted(keys_en[p] for p in pick_en)
    answers_en = {keys_en[p]: en[p]["answer"] for p in pick_en}
    assert all(answers_en[keys_uz[p]] == uz[p]["answer"] for p in pick_uz)
    assert len(pick_uz) == 2000


# ---------------------------------------------------------------------------- chat requests


def test_chat_prompt_is_the_training_format():
    from sona.data.sft_format import render_text

    messages = [
        {"role": "system", "content": "Siz Plane."},
        {"role": "user", "content": " Salom "},
        {"role": "assistant", "content": "Vaalaykum"},
    ]
    start = chat_prompt("Siz Plane.\n\nSalom")
    assert render_text(messages) == start + "Vaalaykum<end_of_turn>\n"


def test_chat_translate_asks_without_examples_and_scores(tmp_path):
    rows = [{"id": "a", "ru": "Привет, 5 раз.", "uz": "Salom, 5 marta."}]
    write_rows(tmp_path, "t.jsonl", rows)
    spec = {
        "name": "c",
        "kind": "translate",
        "test": "t.jsonl",
        "directions": [["ru", "uz"]],
        "max_new_tokens": 20,
        "chat": {"system": "Siz Plane.", "instructions": {"ru-uz": "Tarjima:\n{text}"}},
    }
    prepared = tasks.prepare(spec, tmp_path, {"lang_names": {}}, seed=1)
    assert prepared.requests == [
        GenerationRequest("Siz Plane.\n\nTarjima:\nПривет, 5 раз.", 20, (), chat=True)
    ]
    result, _ = prepared.score(["Salom, 5 marta."])
    assert result["ru-uz"]["chrf_pp"] > 99


def test_only_limits_a_task_to_the_named_models(tmp_path):
    write_rows(tmp_path, "t.jsonl", [{"id": "a", "text": "salom", "group": "uz"}])
    config = {
        "seed": 1,
        "templates": {},
        "tasks": [{"name": "p", "kind": "perplexity", "test": "t.jsonl", "only": ["m1"]}],
    }
    for name, expected in (("m1", {"p"}), ("m2", set())):
        done = run_tasks(
            FakeLM(), config, tmp_path, tmp_path / name, header={"model": {"name": name}}
        )
        assert set(done["tasks"]) == expected


# ---------------------------------------------------------------------------- other Uzbek models


def test_chat_prompt_with_another_models_format():
    assert chat_prompt(" Salom ", "[INST] {message}[/INST]") == "[INST] Salom[/INST]"
    with pytest.raises(ValueError):
        chat_prompt("Salom", "no place for the text")


def test_apst_filter_changes_uzbek_apostrophes_and_leaves_english_alone():
    for mark in "ʻ‘'’`":
        assert apostrophes_to_apst(f"O{mark}zbek tog{mark}, yog{mark}i") == (
            "OAPSTzbek togAPST, yogAPSTi"
        )
    assert apostrophes_to_apst("maʼlumot san'at") == "maAPSTlumot sanAPSTat"
    english = "It's the dogs' dog's bone, don't, we'll, Go's"
    assert apostrophes_to_apst(english) == english
    assert apostrophes_to_apst("'qoʻshtirnoq' ‘soʻz’") == "'qoAPSTshtirnoq' ‘soAPSTz’"
    before, after = TEXT_FILTERS["apst"]
    assert after(before("Oʻzbekiston maʼnosi")) == "O'zbekiston ma'nosi"
