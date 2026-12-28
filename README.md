# IndicPHI-Bench

Evaluation harness and reproduction kit for PII/PHI redaction on Indic clinical text,
across 23 Indian languages and 13 scripts.

Companion to the [IndicPHI](https://github.com/Sidharth1743/IndicPHI) generation
pipeline and the [`indicphi`](https://huggingface.co/datasets/Sidharth1743/indicphi)
dataset. This repository is the *measurement* half: it scores any PII detector on the
same documents with the same character-level metrics, and it includes the transfer
control that turned out to matter more than the benchmark itself.

## The headline, and its caveat

Fine-tuning a 237M-parameter Indic-pretrained encoder on IndicPHI reaches **0.45%
character leakage** on held-out synthetic clinical documents, where every off-the-shelf
tool we tested leaks 60–68%.

But the same six encoders that tie on that benchmark (0.34–0.64%) span **0.4%–31.8%**
recall on *real* human-written Indic text. The benchmark's best model is not the
real-text best; a 2.1× larger variant of the best model scores *better* on the benchmark
and transfers **5.7× worse**; and past ~10k training documents, more data improves the
benchmark and leaves transfer flat.

**Do not select a model on the synthetic number alone.** That is the finding this
harness exists to make measurable — every experiment below is designed so the two
numbers are reported side by side.

## Results

All numbers from [`results/final/results.json`](results/final/results.json); every row
maps to a command in [`REPRODUCE.md`](REPRODUCE.md). Intervals are 95% bootstrap CIs
(2,000 resamples).

### 1. Redaction on held-out synthetic clinical documents

3,982 documents, 58,988 gold spans, 23 languages.

| system | params | strict F1 | redact P | **leakage** ↓ |
|---|---|---|---|---|
| regex patterns | — | 0.455 | 0.999 | 67.57% [67.21, 67.92] |
| GLiNER (zero-shot) | 278M | 0.309 | 0.938 | 65.55% [65.01, 66.16] |
| LFM2.5-PII (purpose-built) | 355M | 0.279 | 0.974 | 63.21% [62.72, 63.70] |
| Microsoft Presidio | — | 0.175 | 0.643 | 60.73% [60.36, 61.12] |
| gpt-5-nano (zero-shot LLM)¹ | — | 0.770 | — | 11.8% |
| GLiNER fine-tuned | 278M | 0.965 | 0.989 | 2.61% [2.36, 2.89] |
| LFM2.5-230M encoder | 230M | 0.982 | 0.996 | 0.64% [0.55, 0.74] |
| LFM2.5-350M encoder | 355M | 0.986 | 0.997 | 0.53% [0.45, 0.61] |
| **MuRIL-base encoder** | **237M** | **0.990** | 0.996 | **0.45% [0.36, 0.54]** |

¹ scored on a 368-document language-stratified sample; every other tool re-scored on
those same documents for that comparison.

Regex has near-perfect precision and still leaks two-thirds: it matches the structured
identifiers it has patterns for and is blind to every name, place and demographic field.
Presidio has the best off-the-shelf leakage and the worst precision — it over-redacts
*and* under-protects. The purpose-built detector's failure is mostly **schema**: 51% of
PII characters here sit in labels its taxonomy has no name for (ABHA ID, BPL ration card,
ASHA worker, village/district geography).

### 2. The same models on *real* human-written Indic text

Naamapadam, 11 languages × 400 sentences, 2,564 person entities. Identical BIO head,
training data and schedule — only the pretrained backbone differs.

| encoder | pretraining | params | synthetic leakage | **real-text PER recall** ↑ |
|---|---|---|---|---|
| LFM2.5-230M | non-Indic | 230M | 0.64% | **0.4%** [0.2, 0.6] |
| mDeBERTa | multilingual | 278M | 0.43% | 4.4% [3.6, 5.1] |
| MuRIL-large | Indic (17 lang) | 505M | 0.39% | 5.6% [4.7, 6.5] |
| XLM-R | multilingual (100 lang) | 278M | 0.44% | 18.5% [17.0, 20.0] |
| IndicBERTv2 | Indic (24 lang) | 278M | **0.34%** | 21.4% [19.9, 22.9] |
| **MuRIL-base** | Indic (17 lang) | 237M | 0.45% | **31.8%** [30.0, 33.6] |

**All six sit within 0.34–0.64% on the benchmark and span 80× on real text.** The
benchmark's best model (IndicBERTv2, 0.34%) is *not* the real-text best. Three controlled
pairs isolate why:

- **capacity hurts** — MuRIL-large vs MuRIL-base: identical corpus, tokenizer and
  languages, 2.1× parameters. Better on the benchmark (0.39% vs 0.45%), **5.7× worse**
  on real text. The extra capacity memorised the generator.
- **paradigm is irrelevant to transfer** — GLiNER vs mDeBERTa-BIO share a backbone and
  differ only in tagging approach: 6× apart in-distribution, **4.4% vs 4.4%** on real text.
- **pretraining decides it** — Indic (31.8%, 21.4%) > generic multilingual (18.5%, 4.4%)
  > non-Indic (0.4%), reproduced across two independent Indic corpora.

Off-the-shelf systems on the same real text: regex 0.0%, GLiNER zero-shot 1.1%
[0.7, 1.6], LFM2.5-PII 4.0% [3.2, 4.7], Presidio 7.4% [6.4, 8.5] — **every one under 8%**.

### 3. More synthetic data stops helping at ~10k documents

| training docs | synthetic leakage ↓ | real-text recall ↑ |
|---|---|---|
| 1,000 | 88.79% | 0.0% |
| 2,500 | 52.16% | 11.6% |
| 5,000 | 3.31% | 9.4% |
| 10,000 | 1.07% | **32.5%** |
| 22,554 (all) | **0.45%** | 31.8% |

The final 2.25× of data halved in-distribution error and moved real-text recall by −0.7
points. At 5,000 documents the benchmark already reads as nearly solved while the model
finds under 10% of real names.

### 4. How much of the real-text gap is the data?

Training the *same* MuRIL-base with the same head on real news data instead:

| training data | real-text PER recall |
|---|---|
| synthetic IndicPHI, 22,554 clinical docs | 31.8% |
| **real Naamapadam, 10k sentences/language** | **93.4%** |

The task is learnable — the architecture reaches 93.4% given real in-domain data, with
*less* of it. What this does **not** separate is synthetic-vs-real from
clinical-vs-news; closing that needs real annotated clinical text (see
[`GOLD_SET_SPEC.md`](GOLD_SET_SPEC.md)).

### 5. NandiBERT against MuRIL (December 2026)

[`results_nandi/`](results_nandi/README.md) tests FrontiersMind's NandiBERT the same way.
It found fewer real names than MuRIL-base at both sizes.

MuRIL's scores there differ from the ones above. The measure is the same, but the models
were retrained: 13.8%, 31.4% and 29.8% (average 25.0%), against 31.8%, 28.2% and 35.2%
here (average 31.7%). Most of the gap is one weak run, which I can't fully explain, so
MuRIL varies more between runs than the ± 2.9 below suggests. MuRIL trained on real news
shows 93.3% there and 93.4% here. That is the same model, scored at full precision instead
of half precision, which changes one name out of 2,726.

### Caveats that belong with these numbers

- **Seed variance exceeds evaluation variance.** Retraining at three seeds: MuRIL-base
  31.7% ± 2.9, IndicBERTv2 22.5% ± 5.3 — the ranges overlap. We make no claim about
  ordering *within* the Indic-pretrained tier; the tier gaps (10–30 points) are what
  survive.
- **The LLM arm is gpt-5-nano only**, sampled at its default temperature (it rejects
  any other), so it is the one non-deterministic system here. Nothing here speaks to
  frontier models.
- Two scripts — Ol Chiki (Santali) and Meetei Mayek (Manipuri) — are absent from every
  encoder we could find, and are the weakest languages for every system tested.

## What is measured

Span-level F1 answers "was this entity found with the right label and boundaries?".
Redaction asks something different: *of all sensitive characters, how many are still
readable after the tool ran?* A name with one uncovered character is still a leak; a
name found but mislabelled is not.

| metric | meaning |
|---|---|
| **leakage** | share of gold PII characters left in the clear (`1 − character recall`). The headline. |
| redaction precision | share of redacted characters that were actually PII (over-redaction) |
| strict / relaxed F1 | conventional span metrics, for comparability |
| detection recall | gold entities touched by any prediction, label ignored |

Character-level scoring is what makes cross-tool comparison fair: regex, Presidio,
GLiNER and each encoder tokenize differently, so tokens are not a common currency but
characters are. Confidence intervals are 2,000-resample bootstraps.

## Layout

```
scripts/
  predictors.py          uniform interface — any tool returning character spans
  evaluate.py            core metrics
  analyze.py             full comparison + bootstrap CIs + per-language tables
  eval_naamapadam.py     real-text transfer test (the control)
  eval_gold.py           score on a real annotated gold set (schema below)
  transfer_stats.py      transfer CIs + benchmark/transfer rank correlation
  train_encoder.py       BIO-head fine-tuning, any HF encoder backbone
  train_gliner.py        GLiNER (prompted-span) fine-tuning
  train_ceiling.py       trained ceiling: same architecture on real data
  figures.py             publication figures
  error_analysis.py      failure modes grouped by what they cost
*.sh                     one runner per experiment (see REPRODUCE.md)
results/final/           frozen results every published number derives from
figures/                 generated figures (PDF + PNG)
data/gold/fixture.jsonl  12-document fixture in the gold-set schema
```

## Quickstart

Needs Python ≥3.10 with `torch` (CUDA), `transformers`, `gliner`, `presidio-analyzer`.
`run.sh` pins one interpreter for everything — set `PY` if yours differs.

```bash
PY=/path/to/python ./run.sh scripts/analyze.py --limit 200 --tools regex,presidio
```

Adding a tool is one class with a `__call__(text) -> [{"start","end","label"}]`; see
`predictors.py`. Nothing else needs to change.

## Reproducing the paper

`REPRODUCE.md` maps every table and figure to the exact command, and documents seven
failure modes that cost real time — including a trainer that silently skips OOM batches
while printing a loss, and a loader that returns a randomly-initialised model without
raising.

**Not included here:** trained checkpoints (~30 GB) and the source corpus. Both are
regenerable from `REPRODUCE.md`, or available from the dataset and model repos.

## The open gap

Every in-distribution number comes from one synthetic generator, and the only real
annotated Indic text available to us is *news*, not clinical — so the transfer result
confounds synthetic-vs-real with clinical-vs-news. `GOLD_SET_SPEC.md` specifies exactly
what would close it: **200–500 real annotated clinical documents**, enough for tool
comparison, not training. `eval_gold.py` already accepts that format and validates it
(offsets, labels, overlaps) before scoring:

```bash
./run.sh scripts/eval_gold.py your_gold.jsonl --validate-only
```

If you have access to real Indic clinical text and can annotate even a few hundred
documents, that single contribution would resolve the central limitation of this work.

## License

MIT. The corpus, pipeline and models are released separately under their own terms;
note that checkpoints derived from LFM2.5 inherit the LFM1.0 license, not MIT.

## Citation

Paper in preparation; citation to follow.
