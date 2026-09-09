"""Freeze every number the paper cites into one file.

Results currently live across five directories, and one of them was silently overwritten
by a narrower run mid-study. This collects the final values into `results/final/` so the
paper cites a single frozen artifact rather than whichever directory was written last.
"""
import json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "final"
OUT.mkdir(parents=True, exist_ok=True)


def load(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None


def main():
    final = {}

    a = load("results_full/analysis.json")
    if a:
        final["tool_comparison"] = {
            r["tool"]: {"leakage": r["leakage"], "ci": [r["ci_low"], r["ci_high"]],
                        "strict_f1": a["per_tool"][r["tool"]]["strict"]["f1"],
                        "char_recall": a["per_tool"][r["tool"]]["redaction"]["char_recall"],
                        "char_precision": a["per_tool"][r["tool"]]["redaction"]["char_precision"]}
            for r in a["leakage_ci"]}
        final["per_language"] = a.get("per_language_all")
        final["threshold_sweep"] = a.get("threshold_sweep")
        final["docs_scored"] = a.get("docs")

    t = load("results_full/transfer_stats.json")
    if t:
        final["transfer"] = t["arms"]
        final["spearman_rho"] = t["spearman_rho"]

    s = load("results_seeds/seed_summary.json")
    if s:
        final["seed_variance"] = s

    c = load("results_scaling/curve.json")
    if c:
        final["scaling_curve"] = c

    ceil = load("models/ceiling-muril-naamapadam/ceiling.json")
    if ceil:
        final["ceiling_real_training_data"] = {"pooled": ceil["pooled"],
                                               "per_lang": ceil["per_lang"]}

    llm = load("results_llm/comparison.json")
    if llm:
        final["llm_arm"] = [
            {"tool": r["tool"], "strict_f1": r["strict"]["f1"],
             "leakage": r["redaction"]["leakage"],
             "char_recall": r["redaction"]["char_recall"],
             "detection_recall": r["redaction"]["entity_detection_recall"]}
            for r in llm]

    (OUT / "results.json").write_text(json.dumps(final, indent=2))

    for f in ("results_full/error_analysis.md",):
        src = ROOT / f
        if src.exists():
            shutil.copy(src, OUT / Path(f).name)

    print(f"frozen -> {OUT}/results.json")
    for k, v in final.items():
        n = len(v) if hasattr(v, "__len__") else 1
        print(f"  {k:<32} {n}")


if __name__ == "__main__":
    main()
