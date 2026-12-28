# Automatic summary (numbers only)

Made by `scripts/nandi_report.py`. Rules: `RULES.md`.

## Verdicts

- **NandiBERT-150M: mixed** (setup A: clear loss, setup B: too close to call). Against the older MuRIL scores: A clear loss, B clear loss.
- **NandiBERT-450M: clear loss** (setup A: clear loss, setup B: clear loss). Against the older MuRIL scores: A clear loss, B clear loss.

## Every seed

| model | seed | person recall | labelled as person | flagged outside gold | flagged share | synthetic leakage |
|---|---|---|---|---|---|---|
| MuRIL-base | 42 | 13.8% | 13.8% | 0.35% | 2.09% | 0.45% |
| MuRIL-base | 1 | 31.4% | 31.0% | 0.90% | 4.90% | - |
| MuRIL-base | 2 | 29.8% | 29.6% | 1.01% | 4.95% | - |
| **MuRIL-base** | **mean of 3** | **25.0%** | 24.8% | 0.75% | 3.98% | |
| NandiBERT-150M, setup A | 42 | 6.0% | 5.9% | 0.10% | 0.77% | 0.29% |
| NandiBERT-150M, setup A | 1 | 9.1% | 8.6% | 0.12% | 1.35% | - |
| NandiBERT-150M, setup A | 2 | 12.1% | 11.8% | 0.12% | 1.39% | - |
| **NandiBERT-150M, setup A** | **mean of 3** | **9.1%** | 8.8% | 0.12% | 1.17% | |
| NandiBERT-150M, setup B | 42 | 9.8% | 9.4% | 0.12% | 1.09% | 0.28% |
| NandiBERT-150M, setup B | 1 | 14.0% | 13.8% | 0.17% | 1.54% | - |
| NandiBERT-150M, setup B | 2 | 16.1% | 15.5% | 0.23% | 1.98% | - |
| **NandiBERT-150M, setup B** | **mean of 3** | **13.3%** | 12.9% | 0.17% | 1.54% | |
| NandiBERT-450M, setup A | 42 | 3.5% | 3.4% | 0.06% | 0.50% | 0.30% |
| NandiBERT-450M, setup A | 1 | 7.7% | 7.6% | 0.06% | 0.92% | - |
| NandiBERT-450M, setup A | 2 | 4.3% | 4.3% | 0.04% | 0.56% | - |
| **NandiBERT-450M, setup A** | **mean of 3** | **5.1%** | 5.1% | 0.05% | 0.66% | |
| NandiBERT-450M, setup B | 42 | 6.6% | 6.5% | 0.10% | 0.69% | 0.28% |
| NandiBERT-450M, setup B | 1 | 9.5% | 9.3% | 0.12% | 1.04% | - |
| NandiBERT-450M, setup B | 2 | 9.1% | 9.0% | 0.13% | 1.23% | - |
| **NandiBERT-450M, setup B** | **mean of 3** | **8.4%** | 8.3% | 0.11% | 0.98% | |

Older MuRIL scores: seed 42 31.8%, seed 1 28.2%, seed 2 35.2%

## Person recall by language (mean over finished seeds)

| language | names | MuRIL-base | NandiBERT-150M, setup A | NandiBERT-150M, setup B | NandiBERT-450M, setup A | NandiBERT-450M, setup B |
|---|---|---|---|---|---|---|
| hi | 248 | 27.8% | 7.9% | 13.0% | 3.9% | 8.9% |
| ta | 227 | 34.9% | 13.4% | 16.7% | 6.3% | 9.3% |
| or | 201 | 14.6% | 2.5% | 4.0% | 0.5% | 3.5% |
| as | 6 | 22.2% | 11.1% | 0.0% | 5.6% | 11.1% |
| bn | 317 | 13.4% | 5.9% | 9.7% | 4.9% | 8.4% |
| ml | 311 | 25.7% | 9.0% | 15.5% | 4.7% | 7.0% |
| mr | 252 | 26.9% | 10.3% | 13.0% | 5.6% | 10.7% |
| pa | 223 | 33.5% | 13.2% | 18.5% | 6.1% | 10.2% |
| te | 300 | 29.3% | 9.8% | 13.4% | 7.3% | 8.6% |
| kn | 238 | 23.1% | 9.4% | 15.0% | 4.5% | 7.6% |
| gu | 241 | 22.5% | 9.5% | 13.7% | 6.6% | 9.8% |

## C: trained on real text (one seed)

| model | names | detection recall | strict P / R / F1 | overlap P / R / F1 |
|---|---|---|---|---|
| muril-saved | 2726 | 93.3% | 84.5% / 84.9% / 84.7% | 91.3% / 91.8% / 91.5% |
| 150m-C-42 | 2726 | 92.4% | 84.6% / 82.7% / 83.7% | 91.8% / 90.4% / 91.1% |
| 450m-C-42 | 2726 | 92.7% | 84.4% / 82.9% / 83.7% | 92.3% / 90.9% / 91.6% |

## Seed-42 agreement on person names

| compared with MuRIL | both found | only MuRIL | only NandiBERT | neither |
|---|---|---|---|---|
| 150m-A | 68 | 286 | 86 | 2124 |
| 150m-B | 96 | 258 | 155 | 2055 |
| 450m-A | 42 | 312 | 47 | 2163 |
| 450m-B | 72 | 282 | 98 | 2112 |

## Failures logged

```
2026-12-26 15:02:08 450m-B-2 train rc=1 gpu=0 log=logs/nandi/450m-B-2.train.log
2026-12-26 15:32:45 450m-A-2 train rc=1 gpu=0 log=logs/nandi/450m-A-2.train.log
2026-12-26 16:03:23 450m-B-2 train rc=1 gpu=0 log=logs/nandi/450m-B-2.train.log
2026-12-26 16:34:00 450m-A-2 train rc=1 gpu=0 log=logs/nandi/450m-A-2.train.log
```

## Changes logged

```
2026-12-25 setup: the pretrained-weight check compared encoder `norm.weight` with `head.norm.weight` for NandiBERT (310/311, still printed as 100%). Fixed: it now uses each module's own key prefix (311/311). Every tensor was also compared in full and is identical, for both sizes and for MuRIL.
2026-12-25 setup: NandiBERT-450M does not fit in 12 GB at batch 8 (out of memory, both setups), so all 450M runs use --grad-checkpointing from the start. Batch size unchanged.
2026-12-25 setup: train_ceiling.py gained a --grad-checkpointing option, for the same reason.
2026-12-25 setup: eval_naamapadam.py also gained --save-preds, which stores each sentence with its flags, for the examples in the report.
2026-12-25 setup: saved MuRIL models for seeds 1 and 2 were missing, so all three MuRIL seeds are retrained. The saved seed-42 model was re-scored first and matched the old result exactly (31.786%).
2026-12-26 finding (nothing changed): train_encoder.py creates the new final layer before the seed is set, so that layer starts from different random values on every run, even with the same --seed. This was already so in the original study. Three starts of the same command gave three different layers. Retrained MuRIL seed 42 scored 13.8% against 31.8% originally, with the same data, library versions and step count. Runs are still fair, independent repeats for every model, but "seed 42" does not name a repeatable run. Left as is so all runs stay comparable.
```
