"""Assemble the data-efficiency curve on both axes.

Plots two quantities against training-set size: in-distribution synthetic leakage, and
real-text transfer recall. Reporting only the first would repeat the mistake the rest of
this study documents -- six encoders tie on the synthetic benchmark while differing 100x
on real text, so in-distribution numbers are known not to track real-world behaviour.

The question this answers is not just "when do we stop generating?" but "does more
synthetic data keep buying real-world capability, or only in-distribution polish?"
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FULL = 22554


def transfer_recall(path, tool="encoder-muril", group="PER"):
    p = Path(path)
    if not p.exists():
        return None, 0
    d = json.loads(p.read_text()).get(tool, {})
    hits = tot = 0
    for lang, v in d.items():
        g = v.get(group)
        if not g or not g["support"]:
            continue
        hits += g["detect_any"] * g["support"]
        tot += g["support"]
    return (hits / tot if tot else None), tot


def synthetic_leakage(path, tool="encoder-muril"):
    p = Path(path)
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    for r in d.get("leakage_ci", []):
        if r["tool"] == tool:
            return r["leakage"]
    pt = d.get("per_tool", {}).get(tool)
    return pt["redaction"]["leakage"] if pt else None


def main():
    points = []
    for n in (1000, 2500, 5000, 10000):
        leak = synthetic_leakage(ROOT / "results_scaling" / str(n) / "analysis.json")
        tr, sup = transfer_recall(ROOT / "results_scaling" / f"naamapadam_{n}.json")
        if leak is not None or tr is not None:
            points.append((n, leak, tr))

    # the full-data point already exists from the main study
    leak_full = synthetic_leakage(ROOT / "results_full" / "analysis.json")
    tr_full, _ = transfer_recall(ROOT / "results_full" / "naamapadam.json")
    if leak_full is not None:
        points.append((FULL, leak_full, tr_full))

    if not points:
        print("no scaling results yet")
        return

    print("\n" + "=" * 72)
    print("DATA-EFFICIENCY CURVE (MuRIL-base, 3 epochs)")
    print("=" * 72)
    print(f"{'train docs':>11} {'synth leakage':>15} {'real PER recall':>17}")
    print("-" * 72)
    for n, leak, tr in points:
        ls = f"{leak*100:.2f}%" if leak is not None else "-"
        ts = f"{tr*100:.1f}%" if tr is not None else "-"
        print(f"{n:>11,} {ls:>15} {ts:>17}")

    # Does more data still buy anything on each axis?
    def delta(idx):
        vals = [(n, v) for n, _, v in points if v is not None] if idx == 2 else \
               [(n, v) for n, v, _ in points if v is not None]
        return vals

    syn = delta(1)
    tra = delta(2)
    print()
    if len(syn) >= 2:
        first, last = syn[0], syn[-1]
        print(f"  synthetic leakage {first[1]*100:.2f}% @{first[0]:,} -> "
              f"{last[1]*100:.2f}% @{last[0]:,}  "
              f"({(first[1]-last[1])/first[1]*100:+.0f}% relative)")
    if len(tra) >= 2:
        first, last = tra[0], tra[-1]
        print(f"  real-text recall  {first[1]*100:.1f}% @{first[0]:,} -> "
              f"{last[1]*100:.1f}% @{last[0]:,}  "
              f"({(last[1]-first[1])/max(first[1],1e-9)*100:+.0f}% relative)")

    if len(syn) >= 3 and len(tra) >= 3:
        # saturation: last doubling's gain vs the first
        print("\n  interpretation:")
        s_late = syn[-1][1] - syn[-2][1]
        t_late = tra[-1][1] - tra[-2][1]
        if s_late < 0 and t_late <= 0:
            print("  more data still improves in-distribution but NOT real-text transfer")
            print("  -> generating more of the same buys benchmark polish, not capability")
        elif t_late > 0:
            print("  both curves still improving -- the data is not saturated")
        else:
            print("  see the table; curves are not cleanly monotone")

    out = ROOT / "results_scaling" / "curve.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        [{"train_docs": n, "synthetic_leakage": l, "transfer_per": t}
         for n, l, t in points], indent=2))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
