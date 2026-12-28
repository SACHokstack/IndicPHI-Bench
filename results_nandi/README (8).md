# Is NandiBERT better than MuRIL at finding names in Indian-language text?

**No, not on this test.** After training on synthetic medical documents, NandiBERT found fewer people's names in real news text than MuRIL-base, a free model from Google. That was true at both NandiBERT sizes. When the models were trained on real news instead, all three came out about level.

| Model | Names found (average of 3 runs) | Verdict, under [rules](RULES.md) written beforehand |
|---|---|---|
| MuRIL-base | **25.0%** | the model to beat |
| NandiBERT-150M | **13.3%** in its recommended setup, 9.1% in mine | **Mixed**: too close to call in its recommended setup, clear loss in mine |
| NandiBERT-450M | **8.4%** in its recommended setup, 5.1% in mine | **Clear loss** in both |

"Too close to call" depends on one unusually weak MuRIL run (13.8%). Against the three MuRIL scores I published in September, the 150M is a clear loss in both setups.

## Every run

Every model learned from the same synthetic documents and was tested on the same 2,564 names in news text, across 11 languages. A name counts as found if any part of it was flagged. The seed sets some of the randomness in training.

| Model | Setup | Seed 42 | Seed 1 | Seed 2 | Average |
|---|---|---|---|---|---|
| MuRIL-base | mine (`--head-norm`) | 13.8% | 31.4% | 29.8% | **25.0%** |
| NandiBERT-150M | recommended by its model card (`--mlm-head`) | 9.8% | 14.0% | 16.1% | **13.3%** |
| NandiBERT-150M | mine (`--head-norm`) | 6.0% | 9.1% | 12.1% | **9.1%** |
| NandiBERT-450M | recommended by its model card (`--mlm-head`) | 6.6% | 9.5% | 9.1% | **8.4%** |
| NandiBERT-450M | mine (`--head-norm`) | 3.5% | 7.7% | 4.3% | **5.1%** |

NandiBERT did better on two side measures: details missed in synthetic documents (0.28–0.30%, against 0.45%) and text flagged outside names, places and organisations (0.05–0.17%, against 0.75%).

**Trained on real news instead** (one run each, 2,726 names, NandiBERT in its recommended setup). "Names found" counts a name if any part of it was flagged, as in the table above. The other columns count exact matches only:

| Model | Names found | Names exactly right | Precision | Recall | F1 |
|---|---|---|---|---|---|
| MuRIL-base (trained in September) | 93.3% | 2,314 | 84.45 | 84.89 | **84.67** |
| NandiBERT-150M | 92.4% | 2,254 | 84.64 | 82.69 | **83.65** |
| NandiBERT-450M | 92.7% | 2,259 | 84.45 | 82.87 | **83.65** |

The equal F1 scores are a coincidence (83.652 and 83.651): the two models have 147 and 446 million parameters.

## Why MuRIL's scores differ from the main README

The [main README](../README.md) gives MuRIL 31.8%, 28.2% and 35.2% (average 31.7%). The measure is the same, but the models are not: two of the September models had been deleted, so I retrained all three. Most of the gap is seed 42, which scored 31.8% then and 13.8% now.

I don't know why that run was so weak. Two things differed: part of the model starts from random values that the seed doesn't control, and the script used another version of the same optimizer (`adamw_torch`, not `adamw_torch_fused`). I haven't shown that either one caused it. Every run in the first table above used the same version. Over all six runs, MuRIL averages 28.4%.

## Time and hardware

- **Total:** 26.3 hours on two NVIDIA RTX 3060 cards (12 GB each), from 25 December 2026, 23:27 to 27 December, 01:45 India time.
- **One training run on one card:** MuRIL 31 minutes, NandiBERT-150M 1 h 48 min, NandiBERT-450M 4 h 19 min (with a slower, memory-saving option). Real-news runs took 17 minutes, 33 minutes and 1 h 23 min.
- **Failures:** four 450M attempts ran out of memory because other programs were using that card. Both affected runs were completed on the other card.

## How to repeat it

Get the data (section 0 of [REPRODUCE.md](../REPRODUCE.md)) and match the versions in [VERSIONS.md](VERSIONS.md). Then, from the main folder:

```bash
hf download FrontiersMind/NandiBERT-150M --revision d5b5f366e3fd12279613bb5333b0ba37699743a3 --local-dir models/NandiBERT-150M
hf download FrontiersMind/NandiBERT-450M --revision b446d067153f279bbf027d0164b30cbffeaa5447 --local-dir models/NandiBERT-450M
hf download google/muril-base-cased
export PY=/path/to/python
./nandi_queue.sh 0      # every run, on GPU 0; start a second copy with 1 to use GPU 1 as well

# MuRIL trained on real news
./run.sh scripts/train_ceiling.py --per-lang 10000 --epochs 2
./run.sh scripts/score_ceiling.py --model models/ceiling-muril-naamapadam/final --out results_nandi/ceiling/muril-saved.json
```

Scores will not match exactly, because the seed doesn't control all the randomness.

## Limits

- **The test text is news, not medical records.** Results on hospital or bank documents could differ.
- **Real-news training had one run per model**, so a one-point gap means little. Three runs each is also few, given how much MuRIL varied.
- **This is my own benchmark**, not an independent one. It tests only finding names, and I didn't tune settings for NandiBERT.
- **FrontiersMind's published name-finding scores (F1 of 77.4 and 72.5) also use Naamapadam**, but its pages don't say how it trained or scored, and mine count only people's names. They can't be compared directly.
- **The rules weren't published in advance.** My computer's file times show they were saved 9 minutes before the first run in the tables, and just before the first short trial.

## Files

- Scores: `real/` (names found), `ceiling/` (real-news training), `synth/` (synthetic documents), `baseline_check/` (September MuRIL) and `AUTO_SUMMARY.md` (everything, with scores by language). Logs: `run_logs/`.
- File names give the model, setup and seed. `A` is my setup, `B` is the recommended one, `C` is real-news training. `.old` logs are failed or stopped attempts, and `tiny_` logs are short trials.
- **Score files and logs say `encoder-muril` for every model.** That is the scoring script's label, not the model tested. Go by the file name.
- Model weights, datasets and per-sentence predictions (which contain the news text) are not included.
