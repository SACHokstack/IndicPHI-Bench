"""Spread of real-text transfer across training seeds.

The paper's argument rests on models that tie in-distribution diverging on transfer.
If transfer recall itself swings across seeds, that argument weakens -- so report the
per-seed values and whether the two arms' ranges overlap at all.
"""
import json
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parent.parent

ORIGINAL = {  # seed 42, from the main study
    "muril": ROOT / "results_full" / "naamapadam.json",
    "indicbert2": ROOT / "results_full" / "naamapadam_indicbert2.json",
}


def per_recall(path, tool="encoder-muril"):
    p = Path(path)
    if not p.exists():
        return None
    d = json.loads(p.read_text()).get(tool, {})
    h = t = 0
    for v in d.values():
        g = v.get("PER")
        if g and g["support"]:
            h += g["detect_any"] * g["support"]
            t += g["support"]
    return h / t if t else None


def main():
    rows = {}
    for arm in ("muril", "indicbert2"):
        vals = []
        v0 = per_recall(ORIGINAL[arm])
        if v0 is not None:
            vals.append((42, v0))
        for f in sorted((ROOT / "results_seeds").glob(f"naamapadam_{arm}_*.json")):
            s = int(f.stem.rsplit("_", 1)[1])
            v = per_recall(f)
            if v is not None:
                vals.append((s, v))
        if vals:
            rows[arm] = sorted(vals)

    if not rows:
        print("no seed results yet")
        return

    print("\n" + "=" * 66)
    print("REAL-TEXT TRANSFER ACROSS TRAINING SEEDS (PER detection recall)")
    print("=" * 66)
    stats = {}
    for arm, vals in rows.items():
        vs = [v for _, v in vals]
        m, sd = mean(vs), (pstdev(vs) if len(vs) > 1 else 0.0)
        stats[arm] = (m, sd, min(vs), max(vs))
        seeds = "  ".join(f"s{s}={v*100:.1f}%" for s, v in vals)
        print(f"\n  {arm:<12} {seeds}")
        print(f"  {'':<12} mean {m*100:.1f}%   sd {sd*100:.1f}   "
              f"range [{min(vs)*100:.1f}, {max(vs)*100:.1f}]  (n={len(vs)})")

    if len(stats) == 2:
        (ma, sa, loa, hia) = stats["muril"]
        (mb, sb, lob, hib) = stats["indicbert2"]
        print("\n" + "-" * 66)
        if loa > hib:
            print(f"  MuRIL's WORST seed ({loa*100:.1f}%) beats IndicBERTv2's BEST "
                  f"({hib*100:.1f}%)")
            print("  -> the gap survives training variance")
        else:
            print(f"  ranges OVERLAP: MuRIL [{loa*100:.1f}, {hia*100:.1f}] vs "
                  f"IndicBERTv2 [{lob*100:.1f}, {hib*100:.1f}]")
            print("  -> the gap does NOT clearly survive training variance; soften the claim")
        print(f"  seed-to-seed sd: muril {sa*100:.1f} pts, indicbert2 {sb*100:.1f} pts")

    out = ROOT / "results_seeds" / "seed_summary.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(
        {a: {"per_seed": dict(v), "mean": stats[a][0], "sd": stats[a][1]}
         for a, v in rows.items()}, indent=2))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
