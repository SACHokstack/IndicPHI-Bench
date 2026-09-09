"""Concrete failure cases for the best model, grouped by failure mode.

Aggregate tables say *how much* is missed; they do not say *what*. This pulls actual
spans the model got wrong, with surrounding context, and sorts them into mechanisms a
reader can act on:

  missed        gold span with no overlapping prediction at all (a leak)
  wrong-label   found the characters, called it the wrong type (not a leak, but a
                schema/consistency problem)
  boundary      overlapping but not exact (partial redaction -- still a leak of the
                uncovered characters)
  spurious      predicted PII where the gold has none (over-redaction)

The distinction matters for a redaction system: `missed` and `boundary` leak data,
`wrong-label` does not, and `spurious` costs utility rather than privacy.
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load_eval  # noqa: E402


def classify(docs, cache, threshold=0.5):
    buckets = defaultdict(list)
    by_label = Counter()
    totals = Counter()

    for d in docs:
        preds = [p for p in cache.get(d["id"], []) if p.get("score", 1.0) >= threshold]
        text = d["text"]
        used = set()

        for g in d["gold"]:
            totals[g["label"]] += 1
            overlaps = [
                (i, p) for i, p in enumerate(preds)
                if g["start"] < p["end"] and g["end"] > p["start"]
            ]
            if not overlaps:
                buckets["missed"].append((d, g, None))
                by_label[g["label"]] += 1
                continue
            exact = [(i, p) for i, p in overlaps
                     if p["start"] == g["start"] and p["end"] == g["end"]]
            same_label = [(i, p) for i, p in overlaps if p["label"] == g["label"]]
            for i, _ in overlaps:
                used.add(i)
            if exact and exact[0][1]["label"] == g["label"]:
                continue
            if same_label:
                buckets["boundary"].append((d, g, same_label[0][1]))
            else:
                buckets["wrong-label"].append((d, g, overlaps[0][1]))

        for i, p in enumerate(preds):
            if i not in used:
                buckets["spurious"].append((d, None, p))

    return buckets, by_label, totals


def show(text, span, width=44):
    lo = max(0, span["start"] - width)
    hi = min(len(text), span["end"] + width)
    before = text[lo:span["start"]].replace("\n", " ")
    core = text[span["start"]:span["end"]].replace("\n", " ")
    after = text[span["end"]:hi].replace("\n", " ")
    return f"...{before}[[{core}]]{after}..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results_full/preds/encoder-muril.json")
    ap.add_argument("--model-name", default="encoder-muril")
    ap.add_argument("--n", type=int, default=8, help="examples shown per bucket")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_full/error_analysis.md")
    args = ap.parse_args()

    docs = load_eval(ROOT / "indicphi" / "eval.jsonl", None)
    cache = json.loads((ROOT / args.preds).read_text())
    docs = [d for d in docs if d["id"] in cache]
    buckets, by_label, totals = classify(docs, cache)

    lines = []
    def emit(s=""):
        print(s)
        lines.append(s)

    emit(f"# Error analysis — {args.model_name}")
    emit()
    emit(f"{len(docs):,} documents, {sum(totals.values()):,} gold spans.")
    emit()
    emit("| failure mode | count | leaks data? |")
    emit("|---|---|---|")
    for k, leaks in [("missed", "yes — nothing covered it"),
                     ("boundary", "partially — uncovered characters remain"),
                     ("wrong-label", "no — characters were covered"),
                     ("spurious", "no — over-redaction, costs utility")]:
        emit(f"| {k} | {len(buckets[k]):,} | {leaks} |")
    emit()

    emit("## Where the leaks are (missed spans by label)")
    emit()
    emit("| label | missed | of total | miss rate |")
    emit("|---|---|---|---|")
    for lbl, n in by_label.most_common(15):
        t = totals[lbl]
        emit(f"| {lbl} | {n} | {t} | {n/t*100:.1f}% |")
    emit()

    rng = random.Random(args.seed)
    for bucket in ("missed", "boundary", "wrong-label", "spurious"):
        items = buckets[bucket]
        if not items:
            continue
        emit(f"## {bucket} — {len(items):,} cases")
        emit()
        sample = rng.sample(items, min(args.n, len(items)))
        for d, g, p in sample:
            if bucket == "spurious":
                emit(f"- **predicted {p['label']}** ({d['lang']}) — "
                     f"`{show(d['text'], p)}`")
            elif bucket == "missed":
                emit(f"- **{g['label']}** ({d['lang']}) — `{show(d['text'], g)}`")
            else:
                got = d["text"][p["start"]:p["end"]].replace("\n", " ")
                emit(f"- **{g['label']} → {p['label']}** ({d['lang']}) — "
                     f"gold `{d['text'][g['start']:g['end']]}` vs predicted `{got}`")
        emit()

    out = ROOT / args.out
    out.write_text("\n".join(lines))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
