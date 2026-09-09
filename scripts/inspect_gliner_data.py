"""Summarise the GLiNER-format splits: sizes, label counts, token-length distribution."""

import json
import sys
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "indicphi"


def pct(sorted_vals, p):
    if not sorted_vals:
        return 0
    return sorted_vals[min(len(sorted_vals) - 1, int(len(sorted_vals) * p))]


def summarise(path):
    with open(path, encoding="utf-8") as fh:
        records = json.load(fh)

    labels = Counter()
    lengths = []
    span_widths = []
    n_spans = []
    bad_spans = 0
    empty = 0

    for rec in records:
        toks = rec["tokenized_text"]
        ner = rec.get("ner", [])
        lengths.append(len(toks))
        n_spans.append(len(ner))
        if not ner:
            empty += 1
        for span in ner:
            start, end, label = span[0], span[1], span[2]
            labels[label] += 1
            if not (0 <= start <= end < len(toks)):
                bad_spans += 1
            span_widths.append(end - start + 1)

    lengths.sort()
    span_widths.sort()

    print(f"\n=== {path.name} ===")
    print(f"documents        : {len(records):,}")
    print(f"empty-NER docs   : {empty:,}")
    print(f"out-of-range span: {bad_spans:,}")
    print(f"total spans      : {sum(n_spans):,}  (mean {sum(n_spans)/len(records):.1f}/doc)")
    print(
        "token len        : "
        f"min={lengths[0]} p50={pct(lengths,0.5)} p90={pct(lengths,0.9)} "
        f"p95={pct(lengths,0.95)} p99={pct(lengths,0.99)} max={lengths[-1]}"
    )
    for cap in (384, 512, 768, 1024):
        over = sum(1 for x in lengths if x > cap)
        print(f"  > {cap:>4} tokens  : {over:,} ({100*over/len(lengths):.1f}%)")
    print(
        "span width       : "
        f"p50={pct(span_widths,0.5)} p90={pct(span_widths,0.9)} max={span_widths[-1]}"
    )
    print(f"distinct labels  : {len(labels)}")
    for label, count in labels.most_common():
        print(f"  {label:<28} {count:>8,}")
    return labels


if __name__ == "__main__":
    names = sys.argv[1:] or ["gliner_train.json", "gliner_eval.json"]
    all_labels = [summarise(DATA / n) for n in names]
    if len(all_labels) == 2:
        only_eval = set(all_labels[1]) - set(all_labels[0])
        only_train = set(all_labels[0]) - set(all_labels[1])
        print(f"\nlabels only in train: {sorted(only_train)}")
        print(f"labels only in eval : {sorted(only_eval)}")
