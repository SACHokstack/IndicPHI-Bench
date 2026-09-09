"""Score PII detectors on the indicphi eval split and compare them head to head.

Three views, because they answer different questions:

  strict      exact character span AND correct label. The NER-paper number.
  relaxed     any character overlap AND correct label. Forgives boundary jitter
              (trailing punctuation, honorifics), which differs arbitrarily between
              tools and is not what redaction cares about.
  redaction   type-agnostic, character level. Of all PII characters in the corpus,
              what fraction did the tool cover? This is the number that matters for
              a redaction pipeline: a leaked Aadhaar is a leak whether or not the
              tool called it an Aadhaar. Its precision side measures over-redaction.

`leakage` = 1 - redaction recall, i.e. the share of sensitive characters left in the
clear. That is the headline risk figure.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_eval(path, limit=None):
    docs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            docs.append(
                {
                    "id": rec["document_id"],
                    "text": rec["text"],
                    "lang": rec.get("document_language_code", "?"),
                    "gold": [
                        {"start": s["start"], "end": s["end"], "label": s["label"]}
                        for s in rec["spans"]
                    ],
                }
            )
            if limit and len(docs) >= limit:
                break
    return docs


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def char_set(spans):
    out = set()
    for s in spans:
        out.update(range(s["start"], s["end"]))
    return out


def match_entities(gold, pred, strict):
    """Greedy one-to-one matching of predictions to gold spans of the same label."""
    used = set()
    tp = 0
    per_label = defaultdict(lambda: [0, 0, 0])  # tp, fp, fn
    for p in pred:
        hit = None
        for i, g in enumerate(gold):
            if i in used or g["label"] != p["label"]:
                continue
            if strict:
                ok = g["start"] == p["start"] and g["end"] == p["end"]
            else:
                ok = g["start"] < p["end"] and g["end"] > p["start"]
            if ok:
                hit = i
                break
        if hit is None:
            per_label[p["label"]][1] += 1
        else:
            used.add(hit)
            tp += 1
            per_label[p["label"]][0] += 1
    for i, g in enumerate(gold):
        if i not in used:
            per_label[g["label"]][2] += 1
    return tp, len(pred) - tp, len(gold) - tp, per_label


def evaluate(name, predictor, docs, verbose=True):
    agg = {k: [0, 0, 0] for k in ("strict", "relaxed")}
    per_label = defaultdict(lambda: [0, 0, 0])
    gold_chars = pred_chars = covered_chars = 0
    detected = total_gold = 0
    t0 = time.time()

    for n, doc in enumerate(docs, 1):
        pred = predictor(doc["text"])
        gold = doc["gold"]

        for mode in ("strict", "relaxed"):
            tp, fp, fn, pl = match_entities(gold, pred, strict=(mode == "strict"))
            agg[mode][0] += tp
            agg[mode][1] += fp
            agg[mode][2] += fn
            if mode == "strict":
                for lbl, (a, b, c) in pl.items():
                    per_label[lbl][0] += a
                    per_label[lbl][1] += b
                    per_label[lbl][2] += c

        g_chars, p_chars = char_set(gold), char_set(pred)
        gold_chars += len(g_chars)
        pred_chars += len(p_chars)
        covered_chars += len(g_chars & p_chars)

        # Type-agnostic entity detection: was this PII touched at all?
        total_gold += len(gold)
        for g in gold:
            if any(g["start"] < p["end"] and g["end"] > p["start"] for p in pred):
                detected += 1

        if verbose and n % 250 == 0:
            print(f"  [{name}] {n}/{len(docs)} docs...", flush=True)

    elapsed = time.time() - t0
    res = {
        "tool": name,
        "docs": len(docs),
        "seconds": round(elapsed, 1),
        "docs_per_sec": round(len(docs) / elapsed, 2) if elapsed else 0,
    }
    for mode in ("strict", "relaxed"):
        p, r, f = prf(*agg[mode])
        res[mode] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}
    red_r = covered_chars / gold_chars if gold_chars else 0
    red_p = covered_chars / pred_chars if pred_chars else 0
    res["redaction"] = {
        "char_precision": round(red_p, 4),
        "char_recall": round(red_r, 4),
        "char_f1": round(2 * red_p * red_r / (red_p + red_r), 4) if red_p + red_r else 0,
        "leakage": round(1 - red_r, 4),
        "entity_detection_recall": round(detected / total_gold, 4) if total_gold else 0,
    }
    res["per_label"] = {
        lbl: dict(zip(("precision", "recall", "f1"), [round(x, 4) for x in prf(*v)]),
                  support=v[0] + v[2])
        for lbl, v in sorted(per_label.items())
    }
    return res


def print_table(results):
    print("\n" + "=" * 104)
    print(f"{'tool':<26} {'strict F1':>10} {'relaxed F1':>11} {'redact R':>10} "
          f"{'redact P':>10} {'LEAKAGE':>9} {'det. R':>8} {'doc/s':>7}")
    print("-" * 104)
    for r in results:
        print(
            f"{r['tool']:<26} {r['strict']['f1']:>10.3f} {r['relaxed']['f1']:>11.3f} "
            f"{r['redaction']['char_recall']:>10.3f} {r['redaction']['char_precision']:>10.3f} "
            f"{r['redaction']['leakage']:>8.1%} {r['redaction']['entity_detection_recall']:>8.3f} "
            f"{r['docs_per_sec']:>7.1f}"
        )
    print("=" * 104)
    print("LEAKAGE = share of gold PII characters left unredacted. Lower is better.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-file", default=str(ROOT / "indicphi" / "eval.jsonl"))
    ap.add_argument("--limit", type=int, default=500, help="docs to score (0 = all)")
    ap.add_argument("--finetuned", default=str(ROOT / "models" / "gliner-indicphi" / "final"))
    ap.add_argument("--zeroshot", default="urchade/gliner_multi_pii-v1")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--tools", default="regex,presidio,gliner-zeroshot,gliner-finetuned")
    ap.add_argument("--spacy-model", default="en_core_web_lg")
    ap.add_argument("--encoder", default=str(ROOT / "models" / "encoder-indicphi" / "final"))
    ap.add_argument("--lfm-hn", default=str(ROOT / "models" / "encoder-lfm-hn" / "final"))
    ap.add_argument("--muril", default=str(ROOT / "models" / "encoder-muril" / "final"))
    ap.add_argument("--liquid-pii",
                    default=str(ROOT / "models" / "LFM2.5-350M-PII-Detector"))
    ap.add_argument("--encoder350",
                    default=str(ROOT / "models" / "encoder350-indicphi" / "final"))
    ap.add_argument("--out", default=str(ROOT / "results" / "comparison.json"))
    args = ap.parse_args()

    from labels import LABELS
    import predictors as P

    docs = load_eval(args.eval_file, args.limit or None)
    print(f"scoring {len(docs)} documents, {sum(len(d['gold']) for d in docs):,} gold spans")

    wanted = [t.strip() for t in args.tools.split(",") if t.strip()]
    builders = {
        "regex": lambda: P.RegexPredictor(),
        "presidio": lambda: P.PresidioPredictor(spacy_model=args.spacy_model),
        "encoder-lfm": lambda: P.EncoderPredictor(args.encoder),
        "encoder-lfm350": lambda: P.EncoderPredictor(args.encoder350),
        "liquid-pii": lambda: P.LiquidPIIPredictor(args.liquid_pii),
        "encoder-muril": lambda: P.EncoderPredictor(args.muril, max_len=512),
        "encoder-lfm-hn": lambda: P.EncoderPredictor(args.lfm_hn),
        "gliner-zeroshot": lambda: P.GLiNERPredictor(args.zeroshot, LABELS, args.threshold),
        "gliner-finetuned": lambda: P.GLiNERPredictor(args.finetuned, LABELS, args.threshold),
    }

    results = []
    for name in wanted:
        if name not in builders:
            print(f"!! unknown tool {name}, skipping")
            continue
        print(f"\n--- {name} ---")
        try:
            predictor = builders[name]()
        except Exception as exc:
            print(f"!! could not load {name}: {exc}")
            continue
        results.append(evaluate(name, predictor, docs))

    print_table(results)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nfull per-label results -> {out}")


if __name__ == "__main__":
    main()
