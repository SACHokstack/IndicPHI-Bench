"""Ceiling reference: train the same encoder on REAL Indic NER data.

Our indicphi-trained models find ~32% of person names in real Indic text. Two things
could explain the other 68%:

  (a) synthetic clinical training data does not transfer, or
  (b) this text is simply hard / the clinical->news domain shift would hurt anything.

This separates them. Same backbone (MuRIL-base), same BIO head, same eval sentences and
the same detection-recall metric -- the only thing that changes is the training data,
which here is Naamapadam's own real news training split. Whatever this scores is what is
achievable on this text with this architecture, so the gap to 32% is attributable to
training data rather than to the task being impossible.

ai4bharat/IndicNER would have served the same purpose but is gated. Training our own is
better anyway: it holds the backbone fixed, which IndicNER would not.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import AutoTokenizer, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_encoder import EncoderForTokenClassification, collate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Naamapadam CoNLL ids -> our 7-tag BIO space
TAG_GROUP = {1: "PER", 2: "PER", 3: "ORG", 4: "ORG", 5: "LOC", 6: "LOC"}
BEGIN = {1, 3, 5}
CEIL_BIO = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
CEIL_ID = {t: i for i, t in enumerate(CEIL_BIO)}


def sentences(path, limit=None, seed=0):
    import pandas as pd

    df = pd.read_parquet(path)
    if limit and len(df) > limit:
        df = df.sample(n=limit, random_state=seed)
    out = []
    for _, row in df.iterrows():
        toks = [str(t) for t in row["tokens"]]
        tags = [int(t) for t in row["ner_tags"]]
        if toks:
            out.append((toks, tags))
    return out


class TokenDS(Dataset):
    """Pre-tokenized words -> subwords, propagating the word tag to its subwords."""

    def __init__(self, rows, tokenizer, max_len=256):
        self.rows = []
        for toks, tags in rows:
            enc = tokenizer(toks, is_split_into_words=True, truncation=True,
                            max_length=max_len)
            wid = enc.word_ids()
            labels, prev = [], None
            for w in wid:
                if w is None:
                    labels.append(-100)
                    continue
                tag = tags[w] if w < len(tags) else 0
                grp = TAG_GROUP.get(tag)
                if grp is None:
                    labels.append(CEIL_ID["O"])
                else:
                    # only the first subword of a B- word keeps B-
                    pre = "B-" if (tag in BEGIN and w != prev) else "I-"
                    labels.append(CEIL_ID[pre + grp])
                prev = w
            self.rows.append({"input_ids": enc["input_ids"],
                              "attention_mask": enc["attention_mask"],
                              "labels": labels})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="google/muril-base-cased")
    ap.add_argument("--output-dir", default=str(ROOT / "models" / "ceiling-muril-naamapadam"))
    ap.add_argument("--langs", default="hi,ta,or,as,bn,ml,mr,pa,te,kn,gu")
    ap.add_argument("--per-lang", type=int, default=30000, help="train sentences per language")
    ap.add_argument("--eval-per-lang", type=int, default=400)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--mlm-head", action="store_true",
                    help="use the pretrained MaskedLM `head` before the classifier "
                         "instead of head-norm (see train_encoder.py)")
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="recompute activations to save memory (450M on a 12GB card)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    langs = args.langs.split(",")

    train_rows, eval_rows = [], []
    for lang in langs:
        tr = ROOT / "data" / "naamapadam" / f"{lang}_train.parquet"
        te = ROOT / "data" / "naamapadam" / f"{lang}_test.parquet"
        if tr.exists():
            train_rows += sentences(tr, args.per_lang)
        if te.exists():
            eval_rows += sentences(te, args.eval_per_lang)
    random.Random(0).shuffle(train_rows)
    print(f"train sentences: {len(train_rows):,}   eval: {len(eval_rows):,}")

    train_ds = TokenDS(train_rows, tok, args.max_len)
    eval_ds = TokenDS(eval_rows, tok, args.max_len)

    model = EncoderForTokenClassification(args.base_model, len(CEIL_BIO),
                                          head_norm=not args.mlm_head,
                                          mlm_head=args.mlm_head)
    for p in model.parameters():
        p.data = p.data.contiguous()

    class ContiguousTrainer(Trainer):
        def _save(self, output_dir=None, state_dict=None):
            for p in self.model.parameters():
                p.data = p.data.contiguous()
            return super()._save(output_dir, state_dict)

    targs = TrainingArguments(
        output_dir=args.output_dir, learning_rate=args.lr, weight_decay=0.01,
        lr_scheduler_type="cosine", warmup_ratio=0.05,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs, eval_strategy="epoch", save_strategy="no",
        logging_steps=100, dataloader_num_workers=4,
        gradient_checkpointing=args.grad_checkpointing,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        report_to="none",
    )
    trainer = ContiguousTrainer(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=lambda b: collate(b, tok.pad_token_id or 0),
    )
    trainer.train()

    out = Path(args.output_dir) / "final"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    tok.save_pretrained(out)
    (out / "bio_labels.json").write_text(json.dumps(CEIL_BIO))
    (out / "meta.json").write_text(json.dumps({
        "base_model": args.base_model, "max_len": args.max_len, "stride": 0,
        "head_norm": not args.mlm_head, "mlm_head": args.mlm_head, "trained_on": "naamapadam", "langs": langs,
        "per_lang": args.per_lang,
    }, indent=2))
    print(f"saved -> {out}")

    # ------------- same metric as the transfer test: PER detection recall -------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)
    hits = total = 0
    per_lang = {}
    for lang in langs:
        te = ROOT / "data" / "naamapadam" / f"{lang}_test.parquet"
        if not te.exists():
            continue
        rows = sentences(te, args.eval_per_lang)
        h = n = 0
        for toks, tags in rows:
            enc = tok(toks, is_split_into_words=True, truncation=True,
                      max_length=args.max_len, return_tensors="pt")
            wid = enc.word_ids()
            with torch.no_grad():
                logits = model(input_ids=enc["input_ids"].to(device),
                               attention_mask=enc["attention_mask"].to(device))["logits"]
            pred = logits.argmax(-1)[0].tolist()
            # any non-O prediction on a word makes that word "covered" (type-agnostic)
            covered = set()
            for pos, w in enumerate(wid):
                if w is not None and pred[pos] != 0:
                    covered.add(w)
            # gold PER words, grouped into entities
            cur = []
            ents = []
            for i, t in enumerate(tags):
                if TAG_GROUP.get(t) == "PER":
                    if t in BEGIN and cur:
                        ents.append(cur)
                        cur = []
                    cur.append(i)
                elif cur:
                    ents.append(cur)
                    cur = []
            if cur:
                ents.append(cur)
            for e in ents:
                n += 1
                if any(i in covered for i in e):
                    h += 1
        per_lang[lang] = (h, n)
        hits += h
        total += n

    print("\n" + "=" * 60)
    print("CEILING: MuRIL-base trained on REAL Naamapadam data")
    print("=" * 60)
    for lang, (h, n) in per_lang.items():
        print(f"  {lang:<5} PER detection recall {h/n*100 if n else 0:>6.1f}%  ({h}/{n})")
    print(f"\n  POOLED: {hits/total*100 if total else 0:.1f}%  ({hits}/{total})")
    print("\n  compare -- same backbone trained on synthetic indicphi: 31.8% [30.0, 33.6]")
    (Path(args.output_dir) / "ceiling.json").write_text(json.dumps(
        {"per_lang": per_lang, "pooled": hits / total if total else 0}, indent=2))


if __name__ == "__main__":
    main()
