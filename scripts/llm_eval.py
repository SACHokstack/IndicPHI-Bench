"""Score the LLM arm against every other tool on an identical, language-stratified sample.

Two things this gets right that a naive run would not:

  * `eval.jsonl` is grouped by language -- 3,982 documents in 23 contiguous runs -- so
    taking the first N documents samples only the first few languages. That mistake cost
    this study a headline number once already. Sampling here is stratified: an equal
    number of documents per language, at a fixed seed.
  * The LLM is expensive, so it is scored on a subset. Every other tool is then
    re-scored on *exactly that subset* from its cached predictions, so the comparison
    table is like-for-like rather than the LLM on 368 documents against everyone else
    on 3,982.
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import evaluate, load_eval  # noqa: E402


def stratified(docs, per_lang, seed=0):
    by = defaultdict(list)
    for d in docs:
        by[d["lang"]].append(d)
    rng = random.Random(seed)
    out = []
    for lang in sorted(by):
        pool = by[lang][:]
        rng.shuffle(pool)
        out.extend(pool[:per_lang])
    return out


def score_from_cache(name, cache, docs, threshold):
    class Feed:
        def __init__(self):
            self.i = 0

        def __call__(self, _text):
            d = docs[self.i]
            self.i += 1
            return [p for p in cache.get(d["id"], [])
                    if p.get("score", 1.0) >= threshold]

    return evaluate(name, Feed(), docs, verbose=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-5-nano")
    ap.add_argument("--per-lang", type=int, default=16,
                    help="documents sampled per language (23 languages)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-file", default=str(ROOT / "indicphi" / "eval.jsonl"))
    ap.add_argument("--compare", default="results_full/preds",
                    help="directory of cached predictions for the other tools")
    ap.add_argument("--out-dir", default=str(ROOT / "results_llm"))
    ap.add_argument("--dry-run", action="store_true",
                    help="show the sample and stop, making no API calls")
    args = ap.parse_args()

    all_docs = load_eval(args.eval_file, None)
    docs = stratified(all_docs, args.per_lang, args.seed)
    langs = sorted({d["lang"] for d in docs})
    print(f"stratified sample: {len(docs)} docs, {len(langs)} languages, "
          f"{sum(len(d['gold']) for d in docs):,} gold spans")
    print(f"  languages: {' '.join(langs)}")
    if args.dry_run:
        return

    from llm_predictor import LLMPredictor

    pred = LLMPredictor(args.model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    llm_cache = {}
    for n, d in enumerate(docs, 1):
        llm_cache[d["id"]] = pred(d["text"])
        if n % 25 == 0:
            print(f"  {n}/{len(docs)}  (api calls {pred.calls}, cached {pred.cached}, "
                  f"out_tok {pred.out_tokens:,})", flush=True)
    (out_dir / f"preds_{args.model}.json").write_text(json.dumps(llm_cache))
    print(f"\napi calls {pred.calls}, cache hits {pred.cached}")
    print(f"tokens: input {pred.in_tokens:,}  output {pred.out_tokens:,}")

    results = [score_from_cache(f"LLM {args.model}", llm_cache, docs, 0.0)]

    cmp_dir = ROOT / args.compare
    for tool, thr in [("regex", 0.0), ("presidio", 0.0), ("liquid-pii", 0.0),
                      ("gliner-zeroshot", 0.5), ("gliner-finetuned", 0.5),
                      ("encoder-muril", 0.5)]:
        f = cmp_dir / f"{tool}.json"
        if not f.exists():
            continue
        cache = json.loads(f.read_text())
        missing = {d["id"] for d in docs} - set(cache)
        if missing:
            print(f"  skipping {tool}: {len(missing)} of {len(docs)} docs not in its cache")
            continue
        results.append(score_from_cache(tool, cache, docs, thr))

    print("\n" + "=" * 92)
    print(f"SAME {len(docs)} DOCUMENTS, ALL TOOLS")
    print("=" * 92)
    print(f"{'tool':<24} {'strict F1':>10} {'redact R':>10} {'redact P':>10} "
          f"{'LEAKAGE':>9} {'det. R':>8}")
    print("-" * 92)
    for r in sorted(results, key=lambda x: x["redaction"]["leakage"]):
        rd = r["redaction"]
        print(f"{r['tool']:<24} {r['strict']['f1']:>10.3f} {rd['char_recall']:>10.3f} "
              f"{rd['char_precision']:>10.3f} {rd['leakage']:>8.1%} "
              f"{rd['entity_detection_recall']:>8.3f}")

    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {out_dir}/comparison.json")


if __name__ == "__main__":
    main()
