# Reproducing every number in the paper

Interpreter: `run.sh` pins one Python with torch+CUDA, gliner, transformers, presidio.
Set `PY=/path/to/python` if yours differs. Figures use this project's own `.venv`
(matplotlib only — no torch needed).

```bash
./run.sh -c "import torch; print(torch.cuda.device_count())"   # expect >= 1
```

All training used **seed 42** unless stated. Encoder runs use `--head-norm` (see
§Gotchas). Every GPU script refuses to start under 8–12 GB free disk, because two runs
were lost to a full disk.

---

## 0. Data

```bash
hf download Sidharth1743/indicphi --repo-type dataset --local-dir indicphi
./run.sh scripts/build_gliner_data.py          # rebuilds GLiNER-format data
```

`build_gliner_data.py` is required only for GLiNER. Every encoder consumes
`indicphi/train.jsonl` (raw text + character spans) directly.

Real-text transfer data:

```bash
for L in hi ta or as bn ml mr pa te kn gu; do
  curl -sL -o data/naamapadam/${L}_test.parquet \
    "https://huggingface.co/api/datasets/ai4bharat/naamapadam/parquet/${L}/test/0.parquet"
  curl -sL -o data/naamapadam/${L}_train.parquet \
    "https://huggingface.co/api/datasets/ai4bharat/naamapadam/parquet/${L}/train/0.parquet"
done
```

## 1. Models

```bash
./scripts/fetch_base_model.sh                                    # GLiNER base
./run.sh scripts/train_gliner.py --base-model models/base/gliner_multi_pii-v1 \
    --epochs 3 --batch-size 4 --grad-checkpointing                # ~3.7h
./train_muril.sh                                                  # MuRIL, ~0.5h
./train_arm.sh xlmr      FacebookAI/xlm-roberta-base               # ~0.6h
./train_arm.sh mdeberta  microsoft/mdeberta-v3-base                # ~1.5h
./train_arm.sh indicbert2 ai4bharat/IndicBERTv2-MLM-only           # ~0.5h
./train_arm.sh murillarge google/muril-large-cased 4               # ~1.5h
```

LFM2.5 arms use `scripts/train_encoder.py --base-model models/LFM2.5-Encoder-230M
--max-len 1024 --batch-size 8`.

## 2. Tables

| paper table | command | output |
|---|---|---|
| main tool comparison (Table 1) | `./run.sh scripts/analyze.py --limit 0 --out-dir results_full --primary encoder-muril --bootstrap 2000 --tools regex,presidio,gliner-zeroshot,liquid-pii,gliner-finetuned,encoder-lfm,encoder-lfm-hn,encoder-lfm350,encoder-muril` | `results_full/analysis.json` |
| transfer + CIs + rho | `./run.sh scripts/transfer_stats.py` | `results_full/transfer_stats.json` |
| real-text transfer | `./run.sh scripts/eval_naamapadam.py --limit 400` | `results_full/naamapadam.json` |
| ceiling (real training data) | `./run.sh scripts/train_ceiling.py --per-lang 10000 --epochs 2` | `models/ceiling-muril-naamapadam/ceiling.json` |
| register holdout | `./train_holdout.sh` | `results_holdout/*/analysis.json` |
| data-efficiency curve | `./scaling_ablation.sh` then `./run.sh scripts/scaling_report.py` | `results_scaling/curve.json` |
| seed variance | `./seed_variance.sh` then `./run.sh scripts/seed_report.py` | `results_seeds/seed_summary.json` |
| LLM arm | `./run.sh scripts/llm_eval.py --per-lang 16` | `results_llm/comparison.json` |
| error analysis | `./run.sh scripts/error_analysis.py` | `results_full/error_analysis.md` |

## 3. Figures

```bash
PYTHONPATH=scripts .venv/bin/python scripts/figures.py     # -> figures/*.pdf, *.png
```

---

## Gotchas that cost us real time

1. **GLiNER silently skips OOM batches.** It prints a loss and saves a checkpoint having
   trained on almost nothing. Always check:
   `grep -c "Skipping batch due to CUDA OOM" <log>` must be **0**.
   Gradient checkpointing is required, not optional.

2. **`AutoModel.from_pretrained` can return a random network.** LFM2.5's checkpoint keys
   are prefixed `lfm2.`, so the body class matches nothing and silently returns random
   weights. `train_encoder.py` verifies against the checkpoint and refuses below 90%
   match — look for `tensors match the checkpoint (100%)`.

3. **`--head-norm` is required for some backbones.** MuRIL emits hidden states with
   std ~0.02 against LFM2.5's ~1.37; an unnormalised linear head sits at chance loss.
   It is inert for well-scaled backbones, so it is on everywhere to keep arms comparable.

4. **`eval.jsonl` is grouped by language** — 3,982 docs in 23 contiguous runs. `--limit N`
   is therefore *not* a random sample; it takes whole languages. Use `--limit 0`, or the
   stratified sampler in `llm_eval.py`.

5. **Prediction caches are keyed by document set, not by model.** Scoring a new model
   under an existing tool name in the same `--out-dir` will silently reuse the old
   model's predictions. Every arm gets its own `results_arm/<name>/`.

6. **GLiNER's label prompts cost ~204 of its 384 tokens** for 50 labels, leaving ~180 for
   text against a ~485-token mean document. Raise `max_len` at train *and* inference.

7. **Reasoning LLMs bill reasoning as output.** gpt-5-nano emits ~5,900 output tokens per
   document, not the ~260 a naive estimate suggests. Measure before budgeting.
