"""Confidence intervals on real-text transfer, and how well the synthetic benchmark
predicts it.

The transfer number now carries the paper's argument, so it needs error bars: 11
languages x 400 sentences is not obviously enough to separate 30.7% from 19.5%.
Resampling is done over *sentences within language*, which is the unit that actually
varies -- resampling languages instead would conflate "this model is better" with
"this language is easier".

The second half quantifies the headline claim. If the synthetic benchmark ranked models
usefully, synthetic leakage and real-text recall would be strongly rank-correlated
(negative: less leakage -> more transfer). Spearman rho over the arms says whether they
are related at all.
"""

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# name -> (transfer json, tool key inside it, synthetic analysis json, tool key, params)
ARMS = [
    ("LFM2.5-230M", "results_full/naamapadam.json", "encoder-lfm",
     "results_full/analysis.json", "encoder-lfm", 230),
    ("mDeBERTa", "results_full/naamapadam_mdeberta.json", "encoder-muril",
     "results_arm/mdeberta/analysis.json", "encoder-muril", 278),
    ("XLM-R", "results_full/naamapadam_xlmr.json", "encoder-muril",
     "results_arm/xlmr/analysis.json", "encoder-muril", 278),
    ("IndicBERTv2", "results_full/naamapadam_indicbert2.json", "encoder-muril",
     "results_arm/indicbert2/analysis.json", "encoder-muril", 278),
    ("MuRIL-base", "results_full/naamapadam.json", "encoder-muril",
     "results_full/analysis.json", "encoder-muril", 237),
    ("MuRIL-large", "results_full/naamapadam_murillarge.json", "encoder-muril",
     "results_arm/murillarge/analysis.json", "encoder-muril", 505),
]


def spearman(xs, ys):
    """Rank correlation, average ranks for ties. Small n, so no scipy dependency."""
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def per_sentence_hits(path, tool, group="PER"):
    """Recover per-language (hits, n) so we can resample.

    eval_naamapadam.py stores aggregates, so reconstruct counts from support and the
    recall rate; the rate times support is integral up to float error.
    """
    data = json.loads(Path(path).read_text()).get(tool, {})
    out = {}
    for lang, d in data.items():
        g = d.get(group)
        if not g or not g["support"]:
            continue
        n = g["support"]
        out[lang] = (round(g["detect_any"] * n), n)
    return out


def boot_ci(counts, n_boot=2000, seed=0):
    """Bootstrap the pooled recall, resampling entities within each language."""
    rng = random.Random(seed)
    langs = list(counts)
    point_h = sum(counts[l][0] for l in langs)
    point_n = sum(counts[l][1] for l in langs)
    point = point_h / point_n if point_n else 0.0

    vals = []
    for _ in range(n_boot):
        h = n = 0
        for l in langs:
            hits, tot = counts[l]
            p = hits / tot if tot else 0.0
            # resample `tot` Bernoulli draws at the observed rate
            hh = sum(1 for _ in range(tot) if rng.random() < p)
            h += hh
            n += tot
        vals.append(h / n if n else 0.0)
    vals.sort()
    return point, vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", default=str(ROOT / "results_full" / "transfer_stats.json"))
    args = ap.parse_args()

    rows = []
    for name, tpath, tkey, spath, skey, params in ARMS:
        if not (ROOT / tpath).exists() or not (ROOT / spath).exists():
            print(f"  skipping {name} (missing results)")
            continue
        counts = per_sentence_hits(ROOT / tpath, tkey)
        if not counts:
            print(f"  skipping {name} (no PER support)")
            continue
        pt, lo, hi = boot_ci(counts, args.bootstrap)

        sd = json.loads((ROOT / spath).read_text())
        ci = [r for r in sd.get("leakage_ci", []) if r["tool"] == skey]
        leak = ci[0]["leakage"] if ci else None
        rows.append({"model": name, "params_m": params, "synthetic_leakage": leak,
                     "transfer_per": pt, "ci_low": lo, "ci_high": hi,
                     "entities": sum(v[1] for v in counts.values())})

    print("\n" + "=" * 86)
    print("REAL-TEXT TRANSFER (PER detection recall) with 95% bootstrap CI")
    print("=" * 86)
    print(f"{'model':<14}{'params':>8}{'synth leak':>12}{'transfer':>10}{'95% CI':>20}{'n':>8}")
    print("-" * 86)
    for r in sorted(rows, key=lambda x: -x["transfer_per"]):
        print(f"{r['model']:<14}{r['params_m']:>7}M{r['synthetic_leakage']*100:>11.2f}%"
              f"{r['transfer_per']*100:>9.1f}%   [{r['ci_low']*100:>5.1f}, {r['ci_high']*100:>5.1f}]"
              f"{r['entities']:>8,}")

    # which pairs actually separate?
    print("\npairwise separation (non-overlapping 95% intervals):")
    srt = sorted(rows, key=lambda x: -x["transfer_per"])
    for i in range(len(srt) - 1):
        a, b = srt[i], srt[i + 1]
        sep = "SEPARATED" if a["ci_low"] > b["ci_high"] else "overlapping"
        print(f"  {a['model']:<14} vs {b['model']:<14} {sep}")

    # ---------------------------------------------------------------- rho
    if len(rows) >= 3:
        leaks = [r["synthetic_leakage"] for r in rows]
        trans = [r["transfer_per"] for r in rows]
        rho = spearman(leaks, trans)
        print("\n" + "=" * 86)
        print("DOES THE SYNTHETIC BENCHMARK PREDICT REAL-TEXT TRANSFER?")
        print("=" * 86)
        print(f"  Spearman rho (synthetic leakage vs transfer recall) = {rho:+.3f}   n={len(rows)} arms")
        print("  A useful benchmark would give a strong NEGATIVE rho (less leakage -> more")
        print("  transfer). rho near 0 means the benchmark carries no ranking information;")
        print("  positive means it ranks models backwards.")
        if rho > 0.3:
            verdict = "INVERTED -- lower synthetic leakage predicts WORSE transfer"
        elif rho > -0.3:
            verdict = "UNINFORMATIVE -- essentially no rank relationship"
        else:
            verdict = "predictive"
        print(f"  verdict: {verdict}")

        best_s = min(rows, key=lambda r: r["synthetic_leakage"])
        best_t = max(rows, key=lambda r: r["transfer_per"])
        print(f"\n  best on synthetic : {best_s['model']} ({best_s['synthetic_leakage']*100:.2f}% leak, "
              f"{best_s['transfer_per']*100:.1f}% transfer)")
        print(f"  best on real text : {best_t['model']} ({best_t['synthetic_leakage']*100:.2f}% leak, "
              f"{best_t['transfer_per']*100:.1f}% transfer)")
        if best_s["model"] != best_t["model"]:
            ratio = best_t["transfer_per"] / best_s["transfer_per"] if best_s["transfer_per"] else 0
            print(f"  -> selecting on the benchmark costs {ratio:.1f}x real-world recall")

        Path(args.out).write_text(json.dumps(
            {"arms": rows, "spearman_rho": rho}, indent=2))
        print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
