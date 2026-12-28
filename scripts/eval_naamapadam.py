"""Transfer test: do the models find PII in real, human-written Indic text?

Everything else in this project is scored on one synthetic generator. Naamapadam is
human-written news/Wikipedia text with manually checked PERSON/ORG/LOCATION
annotations, so it is the only non-synthetic ground available here.

Two things make this a *recall* test, not an F1 test, and both are stated rather than
worked around:

  * Naamapadam annotates only PER/ORG/LOC. Our models also emit dates, IDs, phone
    numbers and so on, which are unannotated here -- so a "false positive" may simply
    be PII that this corpus does not label. Precision is therefore not computable and
    is not reported.
  * Label granularity differs. indicphi splits people into PATIENT_NAME / DOCTOR_NAME /
    ASHA_WORKER_NAME / RELATIVE_NAME and has no generic organisation type at all
    (HOSPITAL_NAME is the closest). So scoring is at group level.

Domain shift is also real and is not the same thing as synthetic-vs-real: these are
news sentences, and the models were trained on clinical documents. A drop here
confounds the two. The type-agnostic `detect@any` column is the most meaningful
number: of the characters a human annotator marked as a person/place/organisation, how
many would this redactor have covered?
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Naamapadam ships CoNLL ids: 0=O, 1/2=PER, 3/4=ORG, 5/6=LOC
TAG_GROUP = {1: "PER", 2: "PER", 3: "ORG", 4: "ORG", 5: "LOC", 6: "LOC"}
BEGIN = {1, 3, 5}

# indicphi labels grouped onto Naamapadam's three categories.
GROUP_LABELS = {
    "PER": {"PATIENT_NAME", "DOCTOR_NAME", "ASHA_WORKER_NAME", "RELATIVE_NAME"},
    "LOC": {"VILLAGE", "DISTRICT", "RESIDENTIAL_ADDRESS"},
    "ORG": {"HOSPITAL_NAME"},
}
LABEL_GROUP = {l: g for g, ls in GROUP_LABELS.items() for l in ls}


def load_split(path, limit=None):
    """Rebuild sentences with character offsets from token/tag arrays."""
    import pandas as pd

    df = pd.read_parquet(path)
    if limit:
        df = df.head(limit)
    docs = []
    for _, row in df.iterrows():
        tokens = [str(t) for t in row["tokens"]]
        tags = [int(t) for t in row["ner_tags"]]
        text, offsets, pos = [], [], 0
        for tok in tokens:
            offsets.append((pos, pos + len(tok)))
            text.append(tok)
            pos += len(tok) + 1
        text = " ".join(text)

        spans, cur = [], None
        for (s, e), tag in zip(offsets, tags):
            grp = TAG_GROUP.get(tag)
            if grp is None:
                if cur:
                    spans.append(cur)
                    cur = None
                continue
            if tag in BEGIN or cur is None or cur["group"] != grp:
                if cur:
                    spans.append(cur)
                cur = {"start": s, "end": e, "group": grp}
            else:
                cur["end"] = e
        if cur:
            spans.append(cur)
        if spans:
            docs.append({"text": text, "gold": spans})
    return docs


def score(name, predictor, docs):
    per_group = defaultdict(lambda: {"n": 0, "any": 0, "grouped": 0})
    gold_chars = covered = 0
    # Recall alone rewards flagging everything, so also count how much text is flagged.
    n_chars = n_flagged = n_outside = n_outside_flagged = 0

    for doc in docs:
        pred = predictor(doc["text"])
        pchars = set()
        for p in pred:
            pchars.update(range(p["start"], p["end"]))

        gchars = {i for g in doc["gold"] for i in range(g["start"], g["end"])}
        solid = {i for i, c in enumerate(doc["text"]) if not c.isspace()}
        n_chars += len(solid)
        n_flagged += len(solid & pchars)
        n_outside += len(solid - gchars)
        n_outside_flagged += len((solid - gchars) & pchars)

        for g in doc["gold"]:
            grp = g["group"]
            st = per_group[grp]
            st["n"] += 1
            hit_any = any(g["start"] < p["end"] and g["end"] > p["start"] for p in pred)
            hit_grp = any(
                g["start"] < p["end"] and g["end"] > p["start"]
                and LABEL_GROUP.get(p["label"]) == grp
                for p in pred
            )
            st["any"] += hit_any
            st["grouped"] += hit_grp

            chars = set(range(g["start"], g["end"]))
            gold_chars += len(chars)
            covered += len(chars & pchars)

    out = {"tool": name, "char_recall": covered / gold_chars if gold_chars else 0.0,
           "flagged_share": n_flagged / n_chars if n_chars else 0.0,
           "flagged_outside_gold": n_outside_flagged / n_outside if n_outside else 0.0,
           "char_counts": {"all": n_chars, "flagged": n_flagged,
                           "outside_gold": n_outside,
                           "outside_gold_flagged": n_outside_flagged}}
    for grp, st in per_group.items():
        out[grp] = {
            "support": st["n"],
            "detect_any": st["any"] / st["n"] if st["n"] else 0.0,
            "group_recall": st["grouped"] / st["n"] if st["n"] else 0.0,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="hi,ta,or,as,bn,ml,mr,pa,te,kn,gu")
    ap.add_argument("--limit", type=int, default=400, help="sentences per language")
    ap.add_argument("--tools", default="regex,presidio,liquid-pii,gliner-finetuned,encoder-muril")
    ap.add_argument("--muril", default=str(ROOT / "models" / "encoder-muril" / "final"))
    ap.add_argument("--lfm", default=str(ROOT / "models" / "encoder-indicphi" / "final"))
    ap.add_argument("--finetuned", default=str(ROOT / "models" / "gliner-indicphi" / "final"))
    ap.add_argument("--zeroshot", default=str(ROOT / "models" / "base" / "gliner_multi_pii-v1"))
    ap.add_argument("--liquid-pii", default=str(ROOT / "models" / "LFM2.5-350M-PII-Detector"))
    ap.add_argument("--spacy-model",
                    default=str(ROOT / "models" / "spacy" / "en_core_web_lg" / "en_core_web_lg-3.8.0"))
    ap.add_argument("--out", default=str(ROOT / "results_full" / "naamapadam.json"))
    ap.add_argument("--save-preds", default=None,
                    help="also write every sentence with its gold and predicted spans")
    args = ap.parse_args()

    import predictors as P
    from labels import LABEL_TEXT

    def build(tool):
        if tool == "regex":
            return P.RegexPredictor()
        if tool == "presidio":
            return P.PresidioPredictor(spacy_model=args.spacy_model)
        if tool == "liquid-pii":
            return P.LiquidPIIPredictor(args.liquid_pii)
        if tool == "gliner-finetuned":
            return P.GLiNERPredictor(args.finetuned, list(LABEL_TEXT), threshold=0.5)
        if tool == "gliner-zeroshot":
            return P.GLiNERPredictor(args.zeroshot, list(LABEL_TEXT), threshold=0.5)
        if tool == "encoder-muril":
            return P.EncoderPredictor(args.muril, max_len=512)
        if tool == "encoder-lfm":
            return P.EncoderPredictor(args.lfm)
        raise ValueError(tool)

    langs = args.langs.split(",")
    tools = args.tools.split(",")
    report = {}
    saved = {}

    for tool in tools:
        pred = build(tool)
        report[tool] = {}
        for lang in langs:
            path = ROOT / "data" / "naamapadam" / f"{lang}_test.parquet"
            if not path.exists():
                continue
            docs = load_split(path, args.limit)
            if args.save_preds:
                preds = [pred(d["text"]) for d in docs]
                saved.setdefault(tool, {})[lang] = [
                    {**d, "pred": p} for d, p in zip(docs, preds)]
                replay = iter(preds)
                report[tool][lang] = score(tool, lambda _: next(replay), docs)
            else:
                report[tool][lang] = score(tool, pred, docs)
            print(f"  {tool:<18} {lang}  {len(docs):>4} sents", flush=True)
        del pred

    # ---------------------------------------------------------------- tables
    for grp in ("PER", "LOC", "ORG"):
        print("\n" + "=" * 92)
        print(f"{grp}: type-agnostic detection recall (did the redactor cover it at all?)")
        print("=" * 92)
        header = f"{'tool':<20}" + "".join(f"{l:>6}" for l in langs) + f"{'MEAN':>8}"
        print(header)
        print("-" * 92)
        for tool in tools:
            vals, cells = [], []
            for l in langs:
                d = report.get(tool, {}).get(l, {}).get(grp)
                if d and d["support"]:
                    vals.append(d["detect_any"])
                    cells.append(f"{d['detect_any']*100:>5.0f}")
                else:
                    cells.append(f"{'-':>5}")
            mean = sum(vals) / len(vals) if vals else 0
            print(f"{tool:<20}" + " ".join(cells) + f"{mean*100:>7.1f}%")

    print("\n" + "=" * 92)
    print("PER: group-labelled recall (found AND called it a person)")
    print("=" * 92)
    for tool in tools:
        vals = [report[tool][l]["PER"]["group_recall"]
                for l in langs if l in report.get(tool, {}) and report[tool][l].get("PER")]
        if vals:
            print(f"  {tool:<20} {sum(vals)/len(vals)*100:>6.1f}%")

    print("\nshare of non-space characters flagged (pooled): all text | outside gold spans")
    for tool in tools:
        c = [r["char_counts"] for r in report[tool].values()]
        tot = {k: sum(x[k] for x in c) for k in c[0]} if c else {}
        if tot:
            print(f"  {tool:<20} {tot['flagged']/tot['all']*100:>6.2f}% | "
                  f"{tot['outside_gold_flagged']/tot['outside_gold']*100:>6.2f}%")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    if args.save_preds:
        Path(args.save_preds).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_preds).write_text(json.dumps(saved, ensure_ascii=False))
    print(f"\nfull results -> {args.out}")
    print("\nNOTE: recall only. Naamapadam annotates just PER/ORG/LOC, so other PII the")
    print("models emit is unannotated here and precision is not computable.")


if __name__ == "__main__":
    main()
