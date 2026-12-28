"""Collect every NandiBERT and MuRIL score and apply results_nandi/RULES.md mechanically.

    ./run.sh scripts/nandi_report.py     # -> results_nandi/summary.json, AUTO_SUMMARY.md,
                                         #    disagreements.json

Works on partial results: missing runs show as "-", and a setup without all three seeds
is "incomplete", never a win or a loss.
"""

import json
import random
from pathlib import Path
from statistics import mean

from seed_report import per_recall

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results_nandi"
SEEDS = (42, 1, 2)
ARMS = [("muril", "A"), ("150m", "A"), ("150m", "B"), ("450m", "A"), ("450m", "B")]
NAMES = {("muril", "A"): "MuRIL-base",
         ("150m", "A"): "NandiBERT-150M, setup A", ("150m", "B"): "NandiBERT-150M, setup B",
         ("450m", "A"): "NandiBERT-450M, setup A", ("450m", "B"): "NandiBERT-450M, setup B"}
OLD_MURIL = {42: "results_full/naamapadam.json", 1: "results_seeds/naamapadam_muril_1.json",
             2: "results_seeds/naamapadam_muril_2.json"}
PERSON = {"PATIENT_NAME", "DOCTOR_NAME", "ASHA_WORKER_NAME", "RELATIVE_NAME"}


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def real_scores(path):
    d = load(path)
    if d is None:
        return None
    langs = d["encoder-muril"]
    per = [v["PER"] for v in langs.values() if v.get("PER")]
    n = sum(p["support"] for p in per)
    out = {"person_recall": per_recall(path), "names": n,
           "labelled_person_recall": sum(p["group_recall"] * p["support"] for p in per) / n,
           "per_lang": {l: {"recall": v["PER"]["detect_any"], "names": v["PER"]["support"]}
                        for l, v in langs.items() if v.get("PER")}}
    counts = [v["char_counts"] for v in langs.values() if "char_counts" in v]
    if counts:
        tot = {k: sum(c[k] for c in counts) for k in counts[0]}
        out["flagged_share"] = tot["flagged"] / tot["all"]
        out["flagged_outside_gold"] = tot["outside_gold_flagged"] / tot["outside_gold"]
    return out


def verdict(runs, base):
    """RULES.md for one setup. runs / base: {seed: scores}."""
    if any(runs.get(s) is None for s in SEEDS) or any(base.get(s) is None for s in SEEDS):
        return "incomplete"
    ours = [runs[s]["person_recall"] for s in SEEDS]
    theirs = [base[s]["person_recall"] for s in SEEDS]
    over = mean(runs[s]["flagged_outside_gold"] for s in SEEDS)
    base_over = [b.get("flagged_outside_gold") for b in base.values()]
    if min(ours) > max(theirs):
        if None in base_over:
            return "recall wins; over-flagging unknown"
        return "clear win" if over <= 1.5 * mean(base_over) else "too close to call"
    if max(ours) < min(theirs):
        return "clear loss"
    return "too close to call"


def combine(a, b):
    if "incomplete" in (a, b):
        return "incomplete"
    return a if a == b else "mixed"


def touches(g, spans):
    return any(g["start"] < p["end"] and g["end"] > p["start"] for p in spans)


def disagreements():
    """Person names that exactly one of the two seed-42 models flagged."""
    base = load(R / "preds_real" / "muril-A-42.json")
    if base is None:
        return None
    out = {}
    for size in ("150m", "450m"):
        for setup in ("A", "B"):
            other = load(R / "preds_real" / f"{size}-{setup}-42.json")
            if other is None:
                continue
            rows = {"both": 0, "neither": 0, "only_muril": [], "only_nandi": []}
            for lang, docs in base["encoder-muril"].items():
                for m, n in zip(docs, other["encoder-muril"][lang]):
                    assert m["text"] == n["text"]
                    for g in m["gold"]:
                        if g["group"] != "PER":
                            continue
                        a, b = touches(g, m["pred"]), touches(g, n["pred"])
                        if a == b:
                            rows["both" if a else "neither"] += 1
                            continue
                        spans = lambda d: [(d["text"][p["start"]:p["end"]], p["label"])
                                           for p in d["pred"]]
                        rows["only_muril" if a else "only_nandi"].append(
                            {"lang": lang, "name": m["text"][g["start"]:g["end"]],
                             "text": m["text"], "muril_flags": spans(m),
                             "nandi_flags": spans(n)})
            # Fixed-seed sample, so the examples are not hand-picked.
            rng = random.Random(0)
            rows["sample"] = {k: rng.sample(rows[k], min(12, len(rows[k])))
                              for k in ("only_muril", "only_nandi")}
            out[f"{size}-{setup}"] = rows
    return out


def pct(x, d=1):
    return "-" if x is None else f"{x * 100:.{d}f}%"


def main():
    scores, synth = {}, {}
    for size, setup in ARMS:
        scores[size, setup] = {s: real_scores(R / "real" / f"{size}-{setup}-{s}.json")
                               for s in SEEDS}
        a = load(R / "synth" / f"{size}-{setup}-42" / "analysis.json")
        synth[size, setup] = a["leakage_ci"][0] if a else None
    base = scores["muril", "A"]
    old = {s: real_scores(ROOT / p) for s, p in OLD_MURIL.items()}

    verdicts = {}
    for size in ("150m", "450m"):
        v = {k: verdict(scores[size, k], base) for k in "AB"}
        o = {k: verdict(scores[size, k], old) for k in "AB"}
        verdicts[size] = {**v, "overall": combine(v["A"], v["B"]),
                          "against_old_muril_scores": {**o, "overall": combine(o["A"], o["B"])}}

    ceiling = {k: load(R / "ceiling" / f"{k}.json")
               for k in ("muril-saved", "150m-C-42", "450m-C-42")}
    diff = disagreements()

    md = ["# Automatic summary (numbers only)", "",
          "Made by `scripts/nandi_report.py`. Rules: `RULES.md`.", "", "## Verdicts", ""]
    for size, v in verdicts.items():
        o = v["against_old_muril_scores"]
        md.append(f"- **NandiBERT-{size.upper()}: {v['overall']}** (setup A: {v['A']}, setup B: "
                  f"{v['B']}). Against the older MuRIL scores: A {o['A']}, B {o['B']}.")
    md += ["", "## Every seed", "",
           "| model | seed | person recall | labelled as person | flagged outside gold | "
           "flagged share | synthetic leakage |", "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for s in SEEDS:
            r = scores[arm][s] or {}
            leak = pct(synth[arm]["leakage"], 2) if s == 42 and synth[arm] else "-"
            md.append(f"| {NAMES[arm]} | {s} | {pct(r.get('person_recall'))} | "
                      f"{pct(r.get('labelled_person_recall'))} | "
                      f"{pct(r.get('flagged_outside_gold'), 2)} | "
                      f"{pct(r.get('flagged_share'), 2)} | {leak} |")
        done = [scores[arm][s] for s in SEEDS if scores[arm][s]]
        if done:
            avg = lambda k: mean(d[k] for d in done)
            md.append(f"| **{NAMES[arm]}** | **mean of {len(done)}** | "
                      f"**{pct(avg('person_recall'))}** | {pct(avg('labelled_person_recall'))} | "
                      f"{pct(avg('flagged_outside_gold'), 2)} | {pct(avg('flagged_share'), 2)} | |")
    md += ["", "Older MuRIL scores: " + ", ".join(
        f"seed {s} {pct(old[s]['person_recall'])}" for s in SEEDS if old[s])]

    md += ["", "## Person recall by language (mean over finished seeds)", ""]
    langs = list(next((r["per_lang"] for a in ARMS for r in scores[a].values() if r), {}))
    if langs:
        names = next(r["per_lang"] for a in ARMS for r in scores[a].values() if r)
        md += ["| language | names | " + " | ".join(NAMES[a] for a in ARMS) + " |",
               "|---|---|" + "---|" * len(ARMS)]
        for l in langs:
            cells = []
            for a in ARMS:
                v = [r["per_lang"][l]["recall"] for r in scores[a].values() if r]
                cells.append(pct(mean(v)) if v else "-")
            md.append(f"| {l} | {names[l]['names']} | " + " | ".join(cells) + " |")

    md += ["", "## C: trained on real text (one seed)", "",
           "| model | names | detection recall | strict P / R / F1 | overlap P / R / F1 |",
           "|---|---|---|---|---|"]
    for k, c in ceiling.items():
        if c is None:
            md.append(f"| {k} | - | - | - | - |")
            continue
        p = c["pooled"]
        tri = lambda d: " / ".join(pct(d[x]) for x in ("precision", "recall", "f1"))
        md.append(f"| {k} | {p['counts']['gold']} | {pct(p['detection_recall'])} | "
                  f"{tri(p['strict'])} | {tri(p['overlap'])} |")

    if diff:
        md += ["", "## Seed-42 agreement on person names", "",
               "| compared with MuRIL | both found | only MuRIL | only NandiBERT | neither |",
               "|---|---|---|---|---|"]
        for k, d in diff.items():
            md.append(f"| {k} | {d['both']} | {len(d['only_muril'])} | "
                      f"{len(d['only_nandi'])} | {d['neither']} |")
        (R / "disagreements.json").write_text(json.dumps(diff, ensure_ascii=False, indent=1))

    for title, f in (("Failures logged", "FAILED.txt"), ("Changes logged", "CHANGES.txt")):
        if (R / f).exists():
            md += ["", f"## {title}", "", "```", (R / f).read_text().strip(), "```"]

    (R / "AUTO_SUMMARY.md").write_text("\n".join(md) + "\n")
    (R / "summary.json").write_text(json.dumps({
        "verdicts": verdicts,
        "real": {f"{a}-{b}": v for (a, b), v in scores.items()},
        "old_muril": old,
        "synthetic_leakage": {f"{a}-{b}-42": v for (a, b), v in synth.items()},
        "ceiling": {k: c and {"pooled": c["pooled"], "per_lang": c["per_lang"]}
                    for k, c in ceiling.items()},
    }, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
