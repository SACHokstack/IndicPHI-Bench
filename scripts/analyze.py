"""Post-hoc analysis of the tool comparison: threshold sweep, per-label, per-language.

Inference is the expensive part, so every tool is run exactly once and its predictions
(with confidence scores) are cached. Every downstream view — the threshold sweep, the
per-label table, the per-language table — is then computed by re-scoring that cache
rather than re-running the models. A 9-point sweep costs one inference pass, not nine.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from evaluate import evaluate, load_eval, prf
from labels import LABEL_TEXT

ROOT = Path(__file__).resolve().parent.parent


def cached(preds_by_doc, threshold=0.0):
    """Turn cached predictions into a predictor callable, optionally score-filtered."""
    store = {}

    def predictor(text):
        return store["current"]

    def run(doc_id):
        store["current"] = [
            p for p in preds_by_doc.get(doc_id, []) if p.get("score", 1.0) >= threshold
        ]

    predictor.set_doc = run
    return predictor


def score_cached(name, preds_by_doc, docs, threshold=0.0):
    """Score a cached prediction set. Mirrors evaluate() but feeds it per-doc cache."""

    class Feed:
        def __init__(self):
            self.i = 0

        def __call__(self, text):
            doc = docs[self.i]
            self.i += 1
            return [
                p for p in preds_by_doc.get(doc["id"], []) if p.get("score", 1.0) >= threshold
            ]

    return evaluate(name, Feed(), docs, verbose=False)


def build_cache(tool, docs, args):
    """Run a tool once over every doc, keeping raw spans and scores."""
    import predictors as P

    print(f"  running {tool} over {len(docs)} docs...", flush=True)
    if tool == "regex":
        pred = P.RegexPredictor()
    elif tool == "presidio":
        pred = P.PresidioPredictor(spacy_model=args.spacy_model)
    elif tool == "gliner-zeroshot":
        pred = P.GLiNERPredictor(args.zeroshot, list(LABEL_TEXT), threshold=args.floor)
    elif tool == "gliner-finetuned":
        pred = P.GLiNERPredictor(args.finetuned, list(LABEL_TEXT), threshold=args.floor)
    elif tool == "encoder-lfm":
        pred = P.EncoderPredictor(args.encoder)
    elif tool == "encoder-lfm350":
        pred = P.EncoderPredictor(args.encoder350)
    elif tool == "liquid-pii":
        pred = P.LiquidPIIPredictor(args.liquid_pii)
    elif tool == "encoder-muril":
        pred = P.EncoderPredictor(args.muril, max_len=512)
    elif tool == "encoder-lfm-hn":
        pred = P.EncoderPredictor(args.lfm_hn)
    else:
        raise ValueError(tool)

    out = {}
    for n, doc in enumerate(docs, 1):
        out[doc["id"]] = pred(doc["text"])
        if n % 500 == 0:
            print(f"    {n}/{len(docs)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-file", default=str(ROOT / "indicphi" / "eval.jsonl"))
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--finetuned", default=str(ROOT / "models" / "gliner-indicphi" / "final"))
    ap.add_argument("--zeroshot", default=str(ROOT / "models" / "base" / "gliner_multi_pii-v1"))
    ap.add_argument("--spacy-model",
                    default=str(ROOT / "models" / "spacy" / "en_core_web_lg" / "en_core_web_lg-3.8.0"))
    ap.add_argument("--floor", type=float, default=0.05,
                    help="inference threshold for the cache; sweep points must be >= this")
    ap.add_argument("--encoder", default=str(ROOT / "models" / "encoder-indicphi" / "final"))
    ap.add_argument("--lfm-hn", default=str(ROOT / "models" / "encoder-lfm-hn" / "final"))
    ap.add_argument("--muril", default=str(ROOT / "models" / "encoder-muril" / "final"))
    ap.add_argument("--liquid-pii",
                    default=str(ROOT / "models" / "LFM2.5-350M-PII-Detector"))
    ap.add_argument("--encoder350",
                    default=str(ROOT / "models" / "encoder350-indicphi" / "final"))
    ap.add_argument("--tools", default="regex,presidio,gliner-zeroshot,gliner-finetuned")
    ap.add_argument("--only-langs", default="",
                    help="score only these document_language_code values")
    ap.add_argument("--only-doc-types", default="",
                    help="score only these doc_type_id values (held-out evaluation)")
    ap.add_argument("--primary", default="encoder-muril",
                    help="model driving the sweep and per-language tables")
    ap.add_argument("--bootstrap", type=int, default=1000,
                    help="bootstrap resamples for leakage confidence intervals")
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "preds").mkdir(parents=True, exist_ok=True)

    docs = load_eval(args.eval_file, args.limit or None)
    only_dt = {x for x in args.only_doc_types.split(",") if x}
    if only_dt:
        import json as _json
        keep = {}
        with open(args.eval_file, encoding="utf-8") as fh:
            for line in fh:
                r = _json.loads(line)
                keep[r["document_id"]] = r.get("doc_type_id")
        docs = [d for d in docs if keep.get(d["id"]) in only_dt]
        print(f"restricted to doc types {sorted(only_dt)}")
    only_lang = {x for x in args.only_langs.split(",") if x}
    if only_lang:
        docs = [d for d in docs if d["lang"] in only_lang]
        print(f"restricted to languages {sorted(only_lang)}")
    print(f"loaded {len(docs)} docs, {sum(len(d['gold']) for d in docs):,} gold spans")

    # A cache built for a different document set must not be reused: missing documents
    # silently score as zero predictions, i.e. total leakage, and the run looks like a
    # catastrophic regression rather than a stale cache.
    doc_ids = {d["id"] for d in docs}

    tools = args.tools.split(",")
    caches = {}
    for tool in tools:
        cache_path = out_dir / "preds" / f"{tool}.json"
        cache = None
        if cache_path.exists():
            cache = json.loads(cache_path.read_text())
            missing = doc_ids - set(cache)
            if missing:
                print(f"  cache for {tool} covers {len(cache)} docs but {len(missing)} "
                      f"of {len(doc_ids)} are missing -- rebuilding")
                cache = None
            else:
                print(f"  reusing cached predictions for {tool}")
        if cache is None:
            cache = build_cache(tool, docs, args)
            cache_path.write_text(json.dumps(cache))
        caches[tool] = cache

    report = {"docs": len(docs)}

    # ---------------------------------------------------------------- sweep
    # Only meaningful for the score-producing models; regex/presidio are not calibrated.
    print("\n" + "=" * 78)
    primary = args.primary if args.primary in caches else "gliner-finetuned"
    print(f"THRESHOLD SWEEP ({primary})")
    print("=" * 78)
    print(f"{'thresh':>7} {'strict F1':>10} {'redact R':>10} {'redact P':>10} "
          f"{'LEAKAGE':>9} {'det. R':>8}")
    print("-" * 78)
    sweep = []
    for t in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        r = score_cached(primary, caches[primary], docs, threshold=t)
        row = {
            "threshold": t,
            "strict_f1": r["strict"]["f1"],
            "char_recall": r["redaction"]["char_recall"],
            "char_precision": r["redaction"]["char_precision"],
            "leakage": r["redaction"]["leakage"],
            "detection_recall": r["redaction"]["entity_detection_recall"],
        }
        sweep.append(row)
        print(f"{t:>7.2f} {row['strict_f1']:>10.3f} {row['char_recall']:>10.3f} "
              f"{row['char_precision']:>10.3f} {row['leakage']:>8.1%} "
              f"{row['detection_recall']:>8.3f}")
    report["threshold_sweep"] = sweep

    best = min(sweep, key=lambda r: r["leakage"])
    print(f"\nlowest leakage {best['leakage']:.1%} at threshold {best['threshold']} "
          f"(char precision {best['char_precision']:.3f})")

    # ------------------------------------------------------------ per label
    print("\n" + "=" * 78)
    print(f"PER-LABEL, {primary} vs best other tool (strict F1, threshold 0.5)")
    print("=" * 78)
    scored = {t: score_cached(t, caches[t], docs, threshold=0.5 if "gliner" in t else 0.0)
              for t in tools}
    report["per_tool"] = scored

    ft = scored[primary]["per_label"]
    rows = []
    for lbl, v in ft.items():
        base = max((scored[t]["per_label"].get(lbl, {}).get("f1", 0.0)
                    for t in tools if t != primary), default=0.0)
        rows.append((v.get("support", 0), lbl, v["f1"], v["recall"], base))
    rows.sort(reverse=True)

    print(f"{'label':<28} {'support':>8} {'F1':>7} {'recall':>7} {'best base':>10} {'gain':>7}")
    print("-" * 78)
    for sup, lbl, f1, rec, base in rows[:25]:
        print(f"{lbl:<28} {sup:>8,} {f1:>7.3f} {rec:>7.3f} {base:>10.3f} {f1-base:>+7.3f}")

    weak = [r for r in rows if r[2] < 0.75 and r[0] >= 20]
    if weak:
        print(f"\nweakest labels (F1 < 0.75, support >= 20):")
        for sup, lbl, f1, rec, base in sorted(weak, key=lambda x: x[2])[:12]:
            print(f"  {lbl:<28} F1 {f1:.3f}  recall {rec:.3f}  n={sup:,}")


    # ------------------------------------------------------------- hybrid
    # Structured identifiers (Aadhaar, MRN, phone, ...) are defined by their format,
    # so a pattern matches them exactly and a learned model can only approximate.
    # Names, villages and free-text fields have no format at all, so patterns cannot
    # reach them. Route each label to the tool whose mechanism suits it: regex owns
    # the 18 labels it has rules for, GLiNER owns the rest. The split is decided by
    # which rules exist, not by test-set scores.
    from predictors import REGEX_RULES

    # Hybrid needs both regex and gliner; skip it when they are not in --tools.
    if "gliner-finetuned" in caches and "regex" in caches:
        hybrid_cache = {}
        for doc in docs:
            rx = [p for p in caches["regex"].get(doc["id"], []) if p["label"] in REGEX_RULES]
            gl = [p for p in caches["gliner-finetuned"].get(doc["id"], [])
                  if p["label"] not in REGEX_RULES and p.get("score", 1.0) >= 0.5]
            hybrid_cache[doc["id"]] = rx + gl
        scored["hybrid(regex-ids + gliner)"] = score_cached(
            "hybrid", hybrid_cache, docs, threshold=0.0
        )

        print("\n" + "=" * 78)
        print("HEAD TO HEAD (threshold 0.5)")
        print("=" * 78)
        print(f"{'tool':<28} {'strict F1':>10} {'redact R':>10} {'redact P':>10} {'LEAKAGE':>9}")
        print("-" * 78)
        for name in tools + ["hybrid(regex-ids + gliner)"]:
            r = scored[name]
            print(f"{name:<28} {r['strict']['f1']:>10.3f} "
                  f"{r['redaction']['char_recall']:>10.3f} "
                  f"{r['redaction']['char_precision']:>10.3f} "
                  f"{r['redaction']['leakage']:>8.1%}")
        report["per_tool"] = scored


    # --------------------------------------------------------- per language
    by_lang = defaultdict(list)
    for d in docs:
        by_lang[d["lang"]].append(d)

    print("\n" + "=" * 78)
    print(f"PER-LANGUAGE ({primary}, threshold 0.5)")
    print("=" * 78)
    print(f"{'lang':<8} {'docs':>6} {'gold':>8} {'strict F1':>10} {'redact R':>10} {'LEAKAGE':>9}")
    print("-" * 78)
    lang_rows = []
    for lang, subset in sorted(by_lang.items(), key=lambda kv: -len(kv[1])):
        if len(subset) < 5:
            continue
        r = score_cached("ft", caches[primary], subset, threshold=0.5)
        gold = sum(len(d["gold"]) for d in subset)
        lang_rows.append({
            "lang": lang, "docs": len(subset), "gold_spans": gold,
            "strict_f1": r["strict"]["f1"],
            "char_recall": r["redaction"]["char_recall"],
            "leakage": r["redaction"]["leakage"],
        })
        print(f"{lang:<8} {len(subset):>6} {gold:>8,} {r['strict']['f1']:>10.3f} "
              f"{r['redaction']['char_recall']:>10.3f} {r['redaction']['leakage']:>8.1%}")
    report["per_language"] = lang_rows



    # --------------------------------------------------- bootstrap intervals
    # The best models differ by ~2 PII characters per thousand. Resample documents
    # with replacement to say whether that separation is real or sampling noise.
    import random as _random

    from evaluate import char_set as _char_set

    def leak_ci(cache, thr, n_boot, seed=0):
        per_doc = []
        for d in docs:
            g = _char_set(d["gold"])
            if not g:
                continue
            pr = [x for x in cache.get(d["id"], []) if x.get("score", 1.0) >= thr]
            per_doc.append((len(g), len(g & _char_set(pr))))
        point = 1 - sum(c for _, c in per_doc) / sum(g for g, _ in per_doc)
        rng = _random.Random(seed)
        n = len(per_doc)
        vals = []
        for _ in range(n_boot):
            gs = cs = 0
            for _ in range(n):
                g, c = per_doc[rng.randrange(n)]
                gs += g
                cs += c
            vals.append(1 - cs / gs)
        vals.sort()
        return point, vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot)]

    print("\n" + "=" * 78)
    print(f"LEAKAGE with 95% bootstrap CI ({args.bootstrap} resamples over documents)")
    print("=" * 78)
    print(f"{'tool':<24} {'leakage':>9} {'95% CI':>22}")
    print("-" * 78)
    ci_rows = []
    for t in tools:
        thr = 0.5 if ("gliner" in t or "encoder" in t) else 0.0
        pt, lo, hi = leak_ci(caches[t], thr, args.bootstrap)
        ci_rows.append({"tool": t, "leakage": pt, "ci_low": lo, "ci_high": hi})
        print(f"{t:<24} {pt:>8.2%}   [{lo:>7.2%}, {hi:>7.2%}]")
    report["leakage_ci"] = ci_rows

    # Do the best two actually separate?
    best = sorted(ci_rows, key=lambda r: r["leakage"])[:2]
    if len(best) == 2:
        a, b = best
        sep = "SEPARATED" if a["ci_high"] < b["ci_low"] else "OVERLAPPING"
        print(f"\ntop two: {a['tool']} vs {b['tool']} -> intervals {sep}")

    # ------------------------------------------------ per-language, all models
    print("\n" + "=" * 78)
    print("PER-LANGUAGE LEAKAGE, all fine-tuned models")
    print("=" * 78)
    tuned = [t for t in tools if "finetuned" in t or "encoder-" in t]
    langs = sorted(by_lang, key=lambda l: -len(by_lang[l]))
    print(f"{'lang':<6} {'docs':>5} " + " ".join(f"{t.replace('encoder-','')[:11]:>12}" for t in tuned))
    print("-" * 78)
    lang_matrix = {}
    for lang in langs:
        subset = by_lang[lang]
        if len(subset) < 5:
            continue
        cells = []
        for t in tuned:
            r = score_cached(t, caches[t], subset, threshold=0.5)
            cells.append(r["redaction"]["leakage"])
        lang_matrix[lang] = dict(zip(tuned, cells))
        print(f"{lang:<6} {len(subset):>5} " + " ".join(f"{c:>11.2%}" for c in cells))
    report["per_language_all"] = lang_matrix

    path = out_dir / "analysis.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\nfull analysis -> {path}")


if __name__ == "__main__":
    main()
