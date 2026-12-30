<div align="center">

# What a 1B Model Gains and Loses

### Adapting Gemma 3 to Uzbek under an On-Device Budget

**Sarvar Islamov**

[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](paper/sona-1.pdf)
[![Code licence](https://img.shields.io/badge/code-Apache_2.0-blue.svg)](LICENSE)
[![Paper licence](https://img.shields.io/badge/paper-CC_BY_4.0-lightgrey.svg)](paper/LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)

[**Paper (PDF)**](paper/sona-1.pdf) · [Results](#results) · [Reproduce](#reproduce-the-benchmark-scores) · [Benchmarks](#benchmarks) · [Citation](#citation)

</div>

---

Language models small enough to run offline on a phone are weak in Uzbek. This paper adapts
**Gemma 3 1B** to Uzbek under a fixed phone budget (a 4-bit file of at most 1 GB, at most
1.2 GB of memory) using only free-tier GPUs, and reports what the adaptation buys and what it
costs. The result, **Sona-1**, is an 806 MB model file: continued pretraining on 500M tokens
(75% Uzbek, with English and Russian replay), then supervised fine-tuning on 42k examples for
Uzbek question answering, Russian–Uzbek translation, summarization and Latin–Cyrillic
conversion.

This repository holds the paper and the code that scores models on its public benchmarks.

> [!NOTE]
> The Sona-1 model is **not publicly available**: part of its training corpus is cleared for
> research use only. The model has not yet been rated by native speakers or tested on a phone.

## Results

Few-shot scores on the frozen, decontaminated test suite (Table 4 of the paper).
Best in bold.

| | Gemma 3 1B<br>(base) | **Sona-1**<br>(1B) | MustaqiLLM<br>(5.2B) |
|---|:---:|:---:|:---:|
| **Translation**, FLORES chrF++ ↑ | | | |
| Russian → Uzbek | 14.8 | **38.7** | 29.5 |
| Uzbek → Russian | 29.3 | **35.2** | 18.2 |
| English → Uzbek | 19.6 | **40.6** | 32.2 |
| Uzbek → English | 38.4 | **47.0** | 28.8 |
| **Script conversion**, character error rate % ↓ | | | |
| Cyrillic → Latin | 21.9 | **2.5** | 34.6 |
| Latin → Cyrillic | 27.1 | **2.2** | 91.0 |
| **Language modelling**, Uzbek Latin bits per byte ↓ | 1.232 | 0.854 | **0.676** |
| **Knowledge**, answer text % (chance 25) ↑ | | | |
| MMLU-Uz | 27.3 | 28.1 | **30.3** |
| INCLUDE-Uz | 26.1 | 28.5 | **35.2** |
| Belebele-Uz | 30.1 | 31.9 | **32.2** |

**What the adaptation buys.** Translation in all four FLORES directions, ahead of a 5B Uzbek
model, and conversion between the Latin and Cyrillic scripts with about 2% character errors,
where seven other released Uzbek models of 1.2–8B parameters make 5–102%.

**What it does not buy.** Knowledge. On Uzbek MMLU, INCLUDE and Belebele the model stays near
chance and trails every model of 2B parameters or more by 11–41 points. A model judge finds
about half of its summaries unfaithful, although they score the best ROUGE-L.

<p align="center">
  <img src="paper/figures/cpt_bpb.png" width="560" alt="Change in validation bits per byte during continued pretraining, relative to Gemma 3 1B">
  <br>
  <em>Change in validation bits per byte during continued pretraining, relative to Gemma 3 1B.</em>
</p>

### Three measurement traps for Uzbek

1. **A skewed answer key.** In TUMLU-mini Uzbek, 49.4% of the gold answers are B, so a model
   that favours B scores far above chance with answer letters. We also report a letter
   accuracy balanced over the four gold letters.
2. **Tokenizers that delete Cyrillic.** Several Uzbek models use tokenizers with no Cyrillic
   letters: given Russian or Cyrillic Uzbek, they see almost nothing.
3. **ROUGE rewards short leads.** Summaries that copy the style of a lead paragraph score
   well on ROUGE-L even when they change names, numbers or outcomes.

## What is in this repository

| Included | Not included |
|---|---|
| The paper ([PDF](paper/sona-1.pdf)) and its LaTeX sources | The Sona-1 model |
| Code that downloads the public benchmarks at pinned revisions | Training code and training data |
| Code that rebuilds the test files exactly as the paper did, checked by SHA-256 | The test sets built from our own corpora (script conversion, summaries, held-out text) |
| The prompts, example answers, subsets and scoring of the paper's runs | The unchecked in-domain translation and SMS sets of the appendix |
| Unit tests | |

With it you can re-run the public benchmark scores of the paper for Gemma 3 1B and for the
other Uzbek models it compares against.

## Reproduce the benchmark scores

Requires Python 3.10 or newer. Full runs need a GPU; `--limit` runs a few items per task on
any machine.

```bash
git clone https://github.com/SarvarAi/sona-1-paper.git
cd sona-1-paper
python -m venv .venv && source .venv/bin/activate
pip install -e ".[hf,dev]"
pytest
```

**1. Download the benchmarks** (about 0.2 GB, into `data/raw/`):

```bash
python scripts/download_benchmarks.py
```

**2. Build the test files** and check them against the paper's checksums:

```bash
python scripts/build_benchmarks.py
# data/eval/eval-v1.0-public: every file is identical to the one the paper used
```

**3. Score a model.** Gemma 3 is gated on Hugging Face: accept its terms on the model page and
run `hf auth login` first.

```bash
python scripts/run_eval.py --model gemma-3-1b-pt --limit 8   # a quick check
python scripts/run_eval.py --model gemma-3-1b-pt             # the full run
python scripts/run_eval.py --model neuronai-2b --tasks flores200,chat_flores200
```

Scores go to `runs/<run_id>/<model>/results.json`, every answer to
`runs/<run_id>/<model>/predictions/`. The models, tasks and prompts are in
[`configs/eval.yaml`](configs/eval.yaml).

The paper's runs used two NVIDIA T4 GPUs on Kaggle with torch 2.15 and transformers 5.27, in
16-bit precision (Gemma: float32 weights with float16 matrix products, because plain float16
overflows). Another GPU, library version or batch size can move a score by a few tenths.

## Benchmarks

| Test | Source | Licence (from its card) |
|---|---|---|
| UzLiB | [`tahrirchi/uzlib`](https://huggingface.co/datasets/tahrirchi/uzlib) | MIT |
| TUMLU (Uzbek) | [`jafarisbarov/TUMLU-mini`](https://huggingface.co/datasets/jafarisbarov/TUMLU-mini) | CC BY 4.0 |
| MMLU-Uz | [`murodbek/MMLU-uz`](https://huggingface.co/datasets/murodbek/MMLU-uz) | Apache 2.0 |
| MMLU (English) | [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu) | MIT |
| RuMMLU | [`MERA-evaluation/MERA`](https://huggingface.co/datasets/MERA-evaluation/MERA) | MIT |
| INCLUDE (Uzbek, Russian) | [`CohereLabs/include-base-44`](https://huggingface.co/datasets/CohereLabs/include-base-44) | Apache 2.0 |
| Belebele (Uzbek, Russian, English) | [`facebook/belebele`](https://huggingface.co/datasets/facebook/belebele) | CC BY-SA 4.0 |
| SIB-200 (Uzbek, Russian, English) | [`Davlan/sib200`](https://huggingface.co/datasets/Davlan/sib200) | CC BY-SA 4.0 |
| Sentiment | [`behbudiy/uzbek-sentiment-analysis`](https://huggingface.co/datasets/behbudiy/uzbek-sentiment-analysis) | MIT |
| News topic | [`risqaliyevds/uzbek-zero-shot-classification`](https://huggingface.co/datasets/risqaliyevds/uzbek-zero-shot-classification) | MIT |
| FLORES-200 | [NLLB release archive](https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz) | CC BY-SA 4.0 |

Each dataset keeps its own licence; this repository does not copy any of them. Revisions are
pinned in [`configs/benchmarks.yaml`](configs/benchmarks.yaml).

## Repository layout

```
├── paper/                            the paper: PDF, LaTeX sources, figure
├── configs/
│   ├── benchmarks.yaml               where each benchmark comes from, how its files are built
│   ├── eval-v1.0-benchmarks.sha256   checksums of the test files the paper used
│   └── eval.yaml                     models, prompts and tasks
├── scripts/
│   ├── download_benchmarks.py
│   ├── build_benchmarks.py
│   └── run_eval.py
├── src/sona/eval/                    loaders, prompts, scoring, paired bootstrap
└── tests/                            unit tests
```

## Citation

```bibtex
@misc{islamov2026sona1,
  title  = {What a 1B Model Gains and Loses: Adapting Gemma 3 to Uzbek under an On-Device Budget},
  author = {Islamov, Sarvar},
  year   = {2026},
  note   = {Preprint}
}
```

## Licence

The code is released under the [Apache License 2.0](LICENSE). The paper is released under
[CC BY 4.0](paper/LICENSE).

Gemma is provided under and subject to the Gemma Terms of Use found at
[ai.google.dev/gemma/terms](https://ai.google.dev/gemma/terms). No Gemma weights are in this
repository, and this work is not affiliated with or endorsed by Google.
