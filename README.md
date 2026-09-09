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
