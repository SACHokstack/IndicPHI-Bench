"""Person-name precision, recall and F1 for models trained on real Naamapadam text.

Uses exactly the test sentences train_ceiling.py evaluates on (400 per language sampled
with seed 0), so every model is compared on the same sentences.

  detection recall  a gold name counts if any of its words got any non-O tag. This is the
                    number train_ceiling.py prints (93.4% for MuRIL).
  strict P/R/F1     the predicted person name must have exactly the gold words.
  overlap P/R/F1    any shared word counts, person label required.

A word takes the tag of its first subword, for every model.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from train_ceiling import BEGIN, ROOT, TAG_GROUP, sentences
from train_encoder import EncoderForTokenClassification


def person_entities(tags):
    """Word tags like B-PER / I-PER / O -> [(first, last)] person spans."""
    ents, cur = [], None
    for i, t in enumerate(tags + ["O"]):
        if t == "I-PER" and cur is not None:
            cur[1] = i
            continue
        if cur is not None:
            ents.append(tuple(cur))
            cur = None
        if t.endswith("-PER"):
            cur = [i, i]
    return ents


def prf(tp_p, n_p, tp_g, n_g):
    p, r = tp_p / n_p if n_p else 0.0, tp_g / n_g if n_g else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=".../final directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-lang", type=int, default=400)
    args = ap.parse_args()

    d = Path(args.model)
    meta = json.loads((d / "meta.json").read_text())
    bio = json.loads((d / "bio_labels.json").read_text())
    tok = AutoTokenizer.from_pretrained(d, trust_remote_code=True)
    model = EncoderForTokenClassification(meta["base_model"], len(bio),
                                          head_norm=meta.get("head_norm", False),
                                          mlm_head=meta.get("mlm_head", False))
    model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    keys = ("gold", "pred", "strict", "over_p", "over_g", "any")
    total, per_lang = dict.fromkeys(keys, 0), {}
    for lang in meta["langs"]:
        c = dict.fromkeys(keys, 0)
        path = ROOT / "data" / "naamapadam" / f"{lang}_test.parquet"
        for toks, tags in sentences(path, args.per_lang):
            enc = tok(toks, is_split_into_words=True, truncation=True,
                      max_length=meta["max_len"], return_tensors="pt")
            with torch.no_grad():
                ids = model(input_ids=enc["input_ids"].to(device),
                            attention_mask=enc["attention_mask"].to(device)
                            )["logits"].argmax(-1)[0].tolist()
            words, touched = ["O"] * len(toks), set()
            seen = set()
            for pos, w in enumerate(enc.word_ids()):
                if w is None:
                    continue
                if bio[ids[pos]] != "O":
                    touched.add(w)
                if w not in seen:
                    seen.add(w)
                    words[w] = bio[ids[pos]]
            gold = person_entities([
                "O" if t not in TAG_GROUP else ("B-" if t in BEGIN else "I-") + TAG_GROUP[t]
                for t in tags])
            pred = person_entities(words)
            hit = lambda a, bs: any(a[0] <= b[1] and a[1] >= b[0] for b in bs)
            c["gold"] += len(gold)
            c["pred"] += len(pred)
            c["strict"] += len(set(gold) & set(pred))
            c["over_p"] += sum(hit(p, gold) for p in pred)
            c["over_g"] += sum(hit(g, pred) for g in gold)
            c["any"] += sum(any(i in touched for i in range(g[0], g[1] + 1)) for g in gold)
        per_lang[lang] = c
        for k in keys:
            total[k] += c[k]

    def summary(c):
        return {"counts": c, "detection_recall": c["any"] / c["gold"] if c["gold"] else 0.0,
                "strict": prf(c["strict"], c["pred"], c["strict"], c["gold"]),
                "overlap": prf(c["over_p"], c["pred"], c["over_g"], c["gold"])}

    res = {"model": args.model, "meta": meta, "pooled": summary(total),
           "per_lang": {l: summary(c) for l, c in per_lang.items()}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res["pooled"], indent=2))


if __name__ == "__main__":
    main()
