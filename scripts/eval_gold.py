"""Evaluate every tool on a REAL annotated clinical gold set.

This is the experiment the study cannot currently run: our transfer number confounds
synthetic-vs-real with clinical-vs-news, because the only real annotated Indic text
available (Naamapadam) is news. A real *clinical* gold set separates them, and it is the
single asset that would convert the weakest claim in the paper into the strongest.

The harness exists before the data so that:
  * the annotation schema is fixed up front, when changing it is still cheap;
  * whoever annotates can validate their file against it immediately;
  * when the data arrives this is one command, not a week of plumbing.

Input format -- JSONL, one document per line (see GOLD_SET_SPEC.md):

    {"document_id": "...", "text": "...", "language": "hi",
     "spans": [{"start": 0, "end": 14, "label": "MRN"}],
     "doc_type": "discharge_summary"}          # doc_type optional

`start`/`end` are Python character offsets into `text` (end-exclusive). Labels must come
from the 50-label indicphi schema; run with --validate-only to check a file before
spending annotation effort on the rest.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import evaluate, print_table  # noqa: E402
from labels import LABEL_TEXT  # noqa: E402


def load_gold(path):
    """Read and validate the gold file, reporting every problem rather than the first."""
    docs, problems = [], []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                problems.append(f"line {n}: invalid JSON ({e})")
                continue
            for field in ("document_id", "text", "spans"):
                if field not in r:
                    problems.append(f"line {n}: missing '{field}'")
            if "text" not in r or "spans" not in r:
                continue

            text = r["text"]
            spans = []
            for i, s in enumerate(r["spans"]):
                if not all(k in s for k in ("start", "end", "label")):
                    problems.append(f"line {n} span {i}: needs start/end/label")
                    continue
                if s["label"] not in LABEL_TEXT:
                    problems.append(f"line {n} span {i}: unknown label {s['label']!r}")
                    continue
                if not (0 <= s["start"] < s["end"] <= len(text)):
                    problems.append(
                        f"line {n} span {i}: offsets {s['start']}-{s['end']} outside "
                        f"text of length {len(text)}")
                    continue
                if "text" in s and text[s["start"]:s["end"]] != s["text"]:
                    problems.append(
                        f"line {n} span {i}: span text {s['text']!r} does not match "
                        f"text[{s['start']}:{s['end']}] = "
                        f"{text[s['start']:s['end']]!r}")
                    continue
                spans.append({"start": s["start"], "end": s["end"], "label": s["label"]})

            # overlapping gold spans break one-to-one matching; flag rather than silently
            # scoring something ambiguous
            ordered = sorted(spans, key=lambda x: x["start"])
            for a, b in zip(ordered, ordered[1:]):
                if b["start"] < a["end"]:
                    problems.append(
                        f"line {n}: overlapping gold spans "
                        f"{a['start']}-{a['end']} and {b['start']}-{b['end']}")

            docs.append({"id": r["document_id"], "text": text, "gold": spans,
                         "lang": r.get("language", "?"),
                         "doc_type": r.get("doc_type", "?")})
    return docs, problems


def describe(docs):
    langs = Counter(d["lang"] for d in docs)
    types = Counter(d["doc_type"] for d in docs)
    labels = Counter(s["label"] for d in docs for s in d["gold"])
    chars = sum(len(d["text"]) for d in docs)
    print(f"  documents      : {len(docs):,}")
    print(f"  characters     : {chars:,}  (mean {chars/max(len(docs),1):.0f}/doc)")
    print(f"  gold spans     : {sum(len(d['gold']) for d in docs):,}")
    print(f"  languages      : {len(langs)}  {' '.join(sorted(langs))}")
    if len(types) > 1 or "?" not in types:
        print(f"  document types : {len(types)}  {' '.join(sorted(types))}")
    print(f"  labels present : {len(labels)} of {len(LABEL_TEXT)}")
    missing = sorted(set(LABEL_TEXT) - set(labels))
    if missing:
        print(f"  labels absent  : {', '.join(missing[:12])}"
              f"{' ...' if len(missing) > 12 else ''}")
    rare = [l for l, c in labels.items() if c < 5]
    if rare:
        print(f"  under 5 examples: {', '.join(sorted(rare))}  "
              f"(per-label numbers for these will be noisy)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold", help="JSONL gold file (see GOLD_SET_SPEC.md)")
    ap.add_argument("--validate-only", action="store_true",
                    help="check the file and print statistics, run no models")
    ap.add_argument("--tools",
                    default="regex,presidio,gliner-finetuned,encoder-muril")
    ap.add_argument("--muril", default=str(ROOT / "models" / "encoder-muril" / "final"))
    ap.add_argument("--finetuned", default=str(ROOT / "models" / "gliner-indicphi" / "final"))
    ap.add_argument("--zeroshot", default=str(ROOT / "models" / "base" / "gliner_multi_pii-v1"))
    ap.add_argument("--liquid-pii", default=str(ROOT / "models" / "LFM2.5-350M-PII-Detector"))
    ap.add_argument("--llm-model", default="gpt-5-nano")
    ap.add_argument("--spacy-model",
                    default=str(ROOT / "models" / "spacy" / "en_core_web_lg" / "en_core_web_lg-3.8.0"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default=str(ROOT / "results" / "gold" / "gold_results.json"))
    args = ap.parse_args()

    docs, problems = load_gold(args.gold)
    print(f"\n=== {args.gold} ===")
    describe(docs)

    if problems:
        print(f"\n  {len(problems)} PROBLEM(S):")
        for p in problems[:25]:
            print(f"    - {p}")
        if len(problems) > 25:
            print(f"    ... and {len(problems)-25} more")
        print("\n  Fix these before scoring; offsets that do not match the text will")
        print("  silently mis-score every tool.")
        if not args.validate_only:
            sys.exit(1)
    else:
        print("\n  validation: OK")

    if args.validate_only or not docs:
        return

    import predictors as P

    def build(tool):
        if tool == "regex":
            return P.RegexPredictor()
        if tool == "presidio":
            return P.PresidioPredictor(spacy_model=args.spacy_model)
        if tool == "liquid-pii":
            return P.LiquidPIIPredictor(args.liquid_pii)
        if tool == "gliner-zeroshot":
            return P.GLiNERPredictor(args.zeroshot, list(LABEL_TEXT), args.threshold)
        if tool == "gliner-finetuned":
            return P.GLiNERPredictor(args.finetuned, list(LABEL_TEXT), args.threshold)
        if tool == "encoder-muril":
            return P.EncoderPredictor(args.muril, max_len=512)
        if tool == "llm":
            from llm_predictor import LLMPredictor
            return LLMPredictor(args.llm_model)
        raise ValueError(tool)

    results = []
    preds_out = {}
    for tool in args.tools.split(","):
        tool = tool.strip()
        if not tool:
            continue
        print(f"\n--- {tool} ---", flush=True)
        try:
            pred = build(tool)
        except Exception as exc:
            print(f"  skipped ({type(exc).__name__}: {exc})")
            continue
        cache = {}

        def wrapped(text, _p=pred, _c=cache):
            spans = _p(text)
            _c[text[:64]] = spans
            return spans

        results.append(evaluate(tool, wrapped, docs))
        preds_out[tool] = {d["id"]: pred(d["text"]) for d in docs}
        del pred

    print_table(results)

    # per-language, since a real gold set is the only place this can be measured honestly
    by_lang = defaultdict(list)
    for d in docs:
        by_lang[d["lang"]].append(d)
    if len(by_lang) > 1:
        print("\n" + "=" * 78)
        print("PER-LANGUAGE LEAKAGE")
        print("=" * 78)
        tools = [r["tool"] for r in results]
        print(f"{'lang':<6}{'docs':>6}" + "".join(f"{t[:13]:>15}" for t in tools))
        print("-" * 78)
        for lang, subset in sorted(by_lang.items(), key=lambda kv: -len(kv[1])):
            cells = []
            for t in tools:
                sub_pred = preds_out[t]

                class Feed:
                    def __init__(self):
                        self.i = 0

                    def __call__(self, _text):
                        d = subset[self.i]
                        self.i += 1
                        return sub_pred.get(d["id"], [])

                r = evaluate(t, Feed(), subset, verbose=False)
                cells.append(f"{r['redaction']['leakage']*100:>14.1f}%")
            print(f"{lang:<6}{len(subset):>6}" + "".join(cells))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"gold_file": args.gold, "docs": len(docs),
                               "results": results}, indent=2))
    print(f"\nsaved -> {out}")
    print("\nCompare against the synthetic-eval numbers in results/final/results.json.")
    print("The gap between them is the synthetic-data penalty, with domain held constant")
    print("-- which is what Naamapadam could not give us.")


if __name__ == "__main__":
    main()
