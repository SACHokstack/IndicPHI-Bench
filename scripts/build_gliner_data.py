"""Rebuild GLiNER-format data from indicphi train/eval.jsonl with script-aware tokenization.

The dataset ships gliner_train.json / gliner_eval.json, but those were tokenized with
GLiNER's default `\\w+` pattern. Python's `\\w` does not match Unicode combining marks
(category Mn), so every Indic vowel sign becomes its own token and words like "টোকা"
shred into ['ট','ো','ক','া']. That inflates documents past GLiNER's max_len and
destroys the subword signal the encoder needs.

Here we tokenize with `[\\p{L}\\p{M}\\p{N}_]+`, remap the character-level `spans`
onto the new tokens, and pack each document into line-aligned chunks that fit the
model window. The official train/eval split is preserved via the `split` field.
"""

import argparse
import json
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path

import regex

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "indicphi"

# Letters, combining marks and digits form a word; anything else non-space is its own token.
TOKEN_RE = regex.compile(r"[\p{L}\p{M}\p{N}_]+(?:[-_][\p{L}\p{M}\p{N}_]+)*|\S")


def tokenize(text):
    """Return (tokens, offsets) where offsets[i] == (char_start, char_end) of tokens[i]."""
    tokens, offsets = [], []
    for m in TOKEN_RE.finditer(text):
        tokens.append(m.group())
        offsets.append((m.start(), m.end()))
    return tokens, offsets


def map_spans(spans, offsets):
    """Map character spans onto token indices. Returns (ner, n_failed)."""
    tok_starts = [ts for ts, _ in offsets]
    tok_ends = [te for _, te in offsets]
    ner, failed = [], 0
    for sp in spans:
        start, end = sp["start"], sp["end"]
        # First token whose end > start, and last token whose start < end.
        lo = bisect_right(tok_ends, start)
        hi = bisect_left(tok_starts, end) - 1
        if lo > hi or lo >= len(offsets):
            failed += 1
            continue
        ner.append([lo, hi, sp["label"]])
    return ner, failed


def line_starts(text):
    """Character offset of the first character of each line."""
    starts, pos = [0], text.find("\n")
    while pos != -1:
        starts.append(pos + 1)
        pos = text.find("\n", pos + 1)
    return starts


def chunk_document(tokens, offsets, ner, text, max_tokens):
    """Split a document into <=max_tokens chunks, preferring line boundaries and
    never cutting through an entity. Yields (tokens, ner) pairs with reindexed spans."""
    if len(tokens) <= max_tokens:
        return [(tokens, ner)]

    # Token indices that start a new line are the preferred cut points.
    line_char_starts = set(line_starts(text))
    line_break_tokens = {i for i, (ts, _) in enumerate(offsets) if ts in line_char_starts}
    # Never cut strictly inside an entity.
    protected = set()
    for s, e, _ in ner:
        protected.update(range(s + 1, e + 1))

    cuts, cursor = [0], 0
    while cursor + max_tokens < len(tokens):
        hard_limit = cursor + max_tokens
        candidates = [
            i for i in line_break_tokens if cursor < i <= hard_limit and i not in protected
        ]
        if candidates:
            nxt = max(candidates)
        else:
            nxt = hard_limit
            while nxt > cursor + 1 and nxt in protected:
                nxt -= 1
            if nxt <= cursor:  # single entity longer than the window; force the cut
                nxt = hard_limit
        cuts.append(nxt)
        cursor = nxt
    cuts.append(len(tokens))

    chunks = []
    for lo, hi in zip(cuts, cuts[1:]):
        if lo == hi:
            continue
        sub_ner = [[s - lo, e - lo, lbl] for s, e, lbl in ner if s >= lo and e < hi]
        chunks.append((tokens[lo:hi], sub_ner))
    return chunks


def build(split_path, out_path, max_tokens, keep_empty):
    stats = Counter()
    length_before, length_after = [], []
    out = []

    with open(split_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            stats["documents"] += 1
            text = rec["text"]
            tokens, offsets = tokenize(text)
            ner, failed = map_spans(rec["spans"], offsets)
            stats["spans_total"] += len(rec["spans"])
            stats["spans_unmapped"] += failed
            length_before.append(len(rec["tokenized_text"]))
            length_after.append(len(tokens))

            for chunk_tokens, chunk_ner in chunk_document(
                tokens, offsets, ner, text, max_tokens
            ):
                if not chunk_ner and not keep_empty:
                    stats["chunks_dropped_empty"] += 1
                    continue
                out.append({"tokenized_text": chunk_tokens, "ner": chunk_ner})
                stats["chunks_kept"] += 1
                stats["spans_kept"] += len(chunk_ner)

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)

    mean = lambda xs: sum(xs) / max(1, len(xs))
    print(f"\n=== {split_path.name} -> {out_path.name} ===")
    print(f"documents          : {stats['documents']:,}")
    print(
        f"mean tokens/doc    : {mean(length_before):.0f} (shipped) "
        f"-> {mean(length_after):.0f} (fixed)   "
        f"[{100*(1-mean(length_after)/mean(length_before)):.0f}% shorter]"
    )
    print(f"chunks written     : {stats['chunks_kept']:,}")
    print(f"chunks dropped     : {stats['chunks_dropped_empty']:,} (no entities)")
    print(f"spans in source    : {stats['spans_total']:,}")
    print(f"spans unmappable   : {stats['spans_unmapped']:,}")
    print(f"spans retained     : {stats['spans_kept']:,}")
    over = sum(1 for x in length_after if x > max_tokens)
    print(f"docs > {max_tokens} tokens  : {over:,} ({100*over/len(length_after):.1f}%) -> chunked")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--keep-empty", action="store_true", help="keep chunks with no entities")
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "eval"):
        build(
            DATA / f"{split}.jsonl",
            out_dir / f"gliner_{split}_fixed.json",
            args.max_tokens,
            args.keep_empty,
        )
