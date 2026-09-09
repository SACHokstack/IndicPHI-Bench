"""Publication figures.

Design rules followed here (they are not stylistic preferences):

  * No dual-axis charts. The headline result compares synthetic leakage against
    real-text recall -- two measures on different scales. Putting them on one pair of
    y-axes would let the axis ranges manufacture or hide the divergence, so they are
    drawn as stacked panels sharing an x-axis instead.
  * Categorical hues are assigned in fixed order from a validated palette, never
    cycled. The scatter has six models, which is past the three-slot all-pairs cap, so
    it uses ONE hue plus direct labels rather than six colours no reader could tell
    apart.
  * Single-series charts get one colour and no legend; the title names the series.
  * Grid and axes stay recessive; values are labelled directly where it aids reading
    rather than on every mark.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

# validated palette (light mode): slot 1 blue, slot 2 orange
BLUE, ORANGE = "#2a78d6", "#eb6834"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8880"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.labelcolor": INK2,
    "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
})
PCT = FuncFormatter(lambda v, _: f"{v:g}%")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote figures/{name}.pdf / .png")


# ---------------------------------------------------------------- fig 1
def fig_divergence():
    """The headline: more synthetic data keeps improving the benchmark, not the world."""
    pts = json.loads((ROOT / "results_scaling" / "curve.json").read_text())
    pts = [p for p in pts if p["synthetic_leakage"] is not None and p["transfer_per"] is not None]
    pts.sort(key=lambda p: p["train_docs"])
    x = [p["train_docs"] for p in pts]
    leak = [p["synthetic_leakage"] * 100 for p in pts]
    tr = [p["transfer_per"] * 100 for p in pts]

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True,
                                 gridspec_kw={"hspace": 0.18})

    a1.plot(x, leak, "-o", color=BLUE, lw=2, ms=6, zorder=3)
    a1.set_ylabel("PII characters left\nunredacted")
    a1.set_title("Synthetic benchmark  —  keeps improving", loc="left", color=INK)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(PCT)
    for i, (xi, yi) in enumerate(zip(x, leak)):
        # first point sits at the top of the panel; label below it to clear the title
        dy = -16 if i == 0 else 9
        a1.annotate(f"{yi:.2f}%", (xi, yi), textcoords="offset points",
                    xytext=(0, dy), ha="center", fontsize=8, color=INK2)

    a2.plot(x, tr, "-o", color=ORANGE, lw=2, ms=6, zorder=3)
    a2.set_ylabel("person names found\nin real Indic text")
    a2.set_title("Real-world transfer  —  flat after 10k documents", loc="left", color=INK)
    a2.set_ylim(-3, 42)
    a2.yaxis.set_major_formatter(PCT)
    a2.set_xlabel("synthetic training documents")
    for xi, yi in zip(x, tr):
        a2.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8, color=INK2)

    a2.set_xscale("log")
    a2.set_xticks(x)
    def klabel(v):
        if v < 1000:
            return str(v)
        k = v / 1000
        return f"{k:.0f}k" if abs(k - round(k)) < 0.05 else f"{k:.1f}k"
    a2.set_xticklabels([klabel(v) for v in x])
    a2.minorticks_off()

    # mark where the two curves part company
    for ax in (a1, a2):
        ax.axvspan(10000, max(x), color="#f0efec", alpha=0.7, zorder=0, lw=0)
    a2.annotate("2.25x more data:\nleakage halves,\ntransfer does not move",
                xy=(15000, 20), fontsize=8, color=INK2, ha="center")

    fig.suptitle("More synthetic data buys benchmark polish, not capability",
                 x=0.02, ha="left", fontsize=11, color=INK)
    save(fig, "fig1_divergence")


# ---------------------------------------------------------------- fig 2
def fig_inversion():
    """Six encoders tie on the benchmark and span 100x on real text."""
    d = json.loads((ROOT / "results_full" / "transfer_stats.json").read_text())
    arms = d["arms"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))

    xs = [a["synthetic_leakage"] * 100 for a in arms]
    ys = [a["transfer_per"] * 100 for a in arms]
    lo = [(a["transfer_per"] - a["ci_low"]) * 100 for a in arms]
    hi = [(a["ci_high"] - a["transfer_per"]) * 100 for a in arms]

    # one hue + direct labels: six categorical colours would not survive all-pairs CVD
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", color=BLUE, ms=8, lw=0,
                elinewidth=1.4, ecolor=BLUE, capsize=3, zorder=3,
                markeredgecolor=SURFACE, markeredgewidth=1.5)

    offsets = {"MuRIL-base": (9, 4), "IndicBERTv2": (9, 2), "XLM-R": (9, 2),
               "MuRIL-large": (-9, 4), "mDeBERTa": (9, -2), "LFM2.5-230M": (-9, 2)}
    for a, x, y in zip(arms, xs, ys):
        dx, dy = offsets.get(a["model"], (8, 4))
        ax.annotate(f"{a['model']}\n{a['params_m']}M", (x, y),
                    textcoords="offset points", xytext=(dx, dy),
                    ha="left" if dx > 0 else "right", fontsize=8, color=INK2)

    ax.set_xlabel("synthetic benchmark leakage  (lower = better)")
    ax.set_ylabel("person names found in real Indic text")
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlim(0.28, 0.72)
    ax.set_ylim(-9, 40)

    # keep the span annotation below every point so it cannot collide with labels
    ax.annotate("", xy=(0.66, -6.2), xytext=(0.30, -6.2),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1))
    ax.annotate("all six models within 0.34–0.64% on the benchmark",
                xy=(0.48, -5.6), ha="center", va="bottom", fontsize=8, color=MUTED)

    ax.set_title("The benchmark does not rank these models\n"
                 "Best on the benchmark (IndicBERTv2) is not best on real text (MuRIL-base)",
                 loc="left", color=INK)
    save(fig, "fig2_inversion")


# ---------------------------------------------------------------- fig 3
def fig_tools():
    """Every off-the-shelf tool leaks 60%+; fine-tuning is the whole difference."""
    d = json.loads((ROOT / "results_full" / "analysis.json").read_text())
    ci = {r["tool"]: r for r in d["leakage_ci"]}
    order = [("regex", "regex patterns", "off-the-shelf"),
             ("gliner-zeroshot", "GLiNER (zero-shot)", "off-the-shelf"),
             ("liquid-pii", "LFM2.5 PII detector", "off-the-shelf"),
             ("presidio", "Microsoft Presidio", "off-the-shelf"),
             ("gliner-finetuned", "GLiNER fine-tuned", "fine-tuned"),
             ("encoder-lfm", "LFM2.5 encoder", "fine-tuned"),
             ("encoder-muril", "MuRIL encoder", "fine-tuned")]
    rows = [(lbl, ci[k]["leakage"] * 100, grp) for k, lbl, grp in order if k in ci]
    rows.sort(key=lambda r: r[1])

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ypos = range(len(rows))
    # magnitude, one series: single hue, darker = worse via the sequential ramp
    mx = max(r[1] for r in rows)
    colors = [SEQ[min(6, int(r[1] / mx * 6) + 1)] for r in rows]
    ax.barh(list(ypos), [r[1] for r in rows], color=colors, height=0.62, zorder=3)
    ax.set_yticks(list(ypos))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel("PII characters left unredacted  (lower = better)")
    ax.set_xlim(0, 76)
    for i, r in enumerate(rows):
        ax.annotate(f"{r[1]:.2f}%" if r[1] < 10 else f"{r[1]:.1f}%",
                    (r[1], i), textcoords="offset points", xytext=(5, 0),
                    va="center", fontsize=8, color=INK2)
    ax.set_title("Off-the-shelf PII tools leak 60–68% of Indic clinical PII\n"
                 "including a purpose-built 2026 multilingual detector",
                 loc="left", color=INK)
    save(fig, "fig3_tools")


# ---------------------------------------------------------------- fig 4
def fig_settings():
    """Four settings on one honest axis: share of PII actually found."""
    ceil = json.loads((ROOT / "models" / "ceiling-muril-naamapadam" / "ceiling.json").read_text())
    d = json.loads((ROOT / "results_full" / "transfer_stats.json").read_text())
    muril = next(a for a in d["arms"] if a["model"] == "MuRIL-base")

    bars = [
        ("in-distribution\n(synthetic clinical)", (1 - muril["synthetic_leakage"]) * 100),
        ("unseen document\nregister", 98.0),
        ("real human text\n(same model)", muril["transfer_per"] * 100),
        ("real human text\n(trained on real data)", ceil["pooled"] * 100),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xs = range(len(bars))
    cols = [BLUE, BLUE, ORANGE, SEQ[4]]
    ax.bar(list(xs), [b[1] for b in bars], color=cols, width=0.6, zorder=3)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([b[0] for b in bars], fontsize=8)
    ax.set_ylabel("share of PII found")
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylim(0, 108)
    for i, b in enumerate(bars):
        ax.annotate(f"{b[1]:.1f}%", (i, b[1]), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=9, color=INK)
    ax.set_title("Synthetic training gives near-perfect in-distribution redaction\n"
                 "and about a third of achievable real-world recall",
                 loc="left", color=INK)
    fig.text(0.005, -0.10,
             "Bars 1–2: character-level redaction recall on synthetic clinical documents.\n"
             "Bars 3–4: entity-level person-name detection recall on real Naamapadam text.\n"
             "Bar 4 is a ceiling — the same encoder trained on real data — not a competing system.",
             fontsize=7, color=MUTED, ha="left", va="top")
    save(fig, "fig4_settings")


# ---------------------------------------------------------------- fig 5
def fig_languages():
    """Per-language leakage; sequential single hue, magnitude encoding."""
    d = json.loads((ROOT / "results_full" / "analysis.json").read_text())
    mat = d.get("per_language_all", {})
    if not mat:
        print("  (no per_language_all; skipping fig5)")
        return
    models = ["gliner-finetuned", "encoder-lfm", "encoder-muril"]
    pretty = ["GLiNER\nfine-tuned", "LFM2.5\nencoder", "MuRIL\nencoder"]
    langs = sorted(mat, key=lambda l: mat[l].get("encoder-muril", 0))

    vals = [[mat[l].get(m, 0) * 100 for m in models] for l in langs]
    vmax = max(max(r) for r in vals)

    fig, ax = plt.subplots(figsize=(4.6, 7.2))
    im = ax.imshow(vals, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "seq", SEQ), aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(pretty, fontsize=8)
    ax.set_yticks(range(len(langs)))
    ax.set_yticklabels(langs, fontsize=8)
    ax.grid(False)
    for i in range(len(langs)):
        for j in range(len(models)):
            v = vals[i][j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="#ffffff" if v > vmax * 0.55 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("leakage %", fontsize=8)
    cb.outline.set_visible(False)
    ax.set_title("Leakage by language\n(lower is better)", loc="left", color=INK)
    save(fig, "fig5_languages")


# ---------------------------------------------------------------- fig 6
# Architecture metadata that is not in the result JSONs: paradigm, what the encoder was
# pretrained on, and its tokenizer efficiency on this corpus (chars per token, measured
# over 400 eval documents). Seed-variance sd is included where measured.
ARCH = {
    "GLiNER-ft":    dict(params=278, para="prompted spans", pre="multilingual (mDeBERTa)", chtok=2.26, sd=None),
    "mDeBERTa":     dict(params=278, para="BIO head",       pre="multilingual",            chtok=2.26, sd=None),
    "LFM2.5-230M":  dict(params=230, para="BIO head",       pre="non-Indic",               chtok=0.63, sd=None),
    "XLM-R":        dict(params=278, para="BIO head",       pre="multilingual (100 lang)", chtok=2.51, sd=None),
    "IndicBERTv2":  dict(params=278, para="BIO head",       pre="Indic (24 lang)",         chtok=3.64, sd=5.3),
    "MuRIL-base":   dict(params=237, para="BIO head",       pre="Indic (17 lang)",         chtok=3.31, sd=2.9),
    "MuRIL-large":  dict(params=505, para="BIO head",       pre="Indic (17 lang)",         chtok=3.31, sd=None),
}


def fig_architectures():
    """Architecture and pretraining beside both performance axes."""
    t = json.loads((ROOT / "results_full" / "transfer_stats.json").read_text())
    rows = {a["model"]: (a["synthetic_leakage"] * 100, a["transfer_per"] * 100)
            for a in t["arms"]}

    # GLiNER lives in the main analysis rather than the encoder sweep
    d = json.loads((ROOT / "results_full" / "analysis.json").read_text())
    g = [r for r in d["leakage_ci"] if r["tool"] == "gliner-finetuned"]
    n = json.loads((ROOT / "results_full" / "naamapadam.json").read_text())
    gd = n.get("gliner-finetuned", {})
    h = tot = 0
    for v in gd.values():
        pp = v.get("PER")
        if pp and pp["support"]:
            h += pp["detect_any"] * pp["support"]
            tot += pp["support"]
    if g and tot:
        rows["GLiNER-ft"] = (g[0]["leakage"] * 100, h / tot * 100)

    order = sorted(rows, key=lambda m: -rows[m][1])          # by real-world transfer
    ys = list(range(len(order)))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True,
                                 gridspec_kw={"wspace": 0.08, "width_ratios": [1, 1.25]})

    # left: synthetic benchmark
    a1.barh(ys, [rows[m][0] for m in order], color=BLUE, height=0.6, zorder=3)
    a1.set_xlabel("synthetic benchmark leakage")
    a1.set_title("In-distribution  (lower = better)", loc="left", color=INK, fontsize=9)
    a1.xaxis.set_major_formatter(PCT)
    a1.set_xlim(0, 3.1)
    for i, m in enumerate(order):
        a1.annotate(f"{rows[m][0]:.2f}%", (rows[m][0], i), textcoords="offset points",
                    xytext=(4, 0), va="center", fontsize=8, color=INK2)

    # right: real-world transfer, with seed range where measured
    a2.barh(ys, [rows[m][1] for m in order], color=ORANGE, height=0.6, zorder=3)
    for i, m in enumerate(order):
        sd = ARCH.get(m, {}).get("sd")
        if sd:
            a2.errorbar(rows[m][1], i, xerr=sd, fmt="none", ecolor=INK2,
                        elinewidth=1.2, capsize=3, zorder=4)
        lbl = f"{rows[m][1]:.1f}%" + (f" ±{sd:.1f}" if sd else "")
        a2.annotate(lbl, (rows[m][1] + (sd or 0), i), textcoords="offset points",
                    xytext=(5, 0), va="center", fontsize=8, color=INK2)
    a2.set_xlabel("person names found in real Indic text")
    a2.set_title("Real-world transfer  (higher = better)", loc="left", color=INK, fontsize=9)
    a2.xaxis.set_major_formatter(PCT)
    a2.set_xlim(0, 44)

    labels = []
    for m in order:
        a = ARCH.get(m, {})
        labels.append(f"{m}\n{a.get('params','?')}M · {a.get('pre','?')}")
    a1.set_yticks(ys)
    a1.set_yticklabels(labels, fontsize=8)
    a1.invert_yaxis()

    # paradigm is the one architectural axis that is not pretraining
    for i, m in enumerate(order):
        if ARCH.get(m, {}).get("para") == "prompted spans":
            for ax in (a1, a2):
                ax.axhspan(i - 0.42, i + 0.42, color="#f0efec", zorder=0, lw=0)

    fig.suptitle("Same task, same data: architecture decides in-distribution score, "
                 "pretraining decides transfer", x=0.02, ha="left", fontsize=11, color=INK)
    fig.text(0.02, -0.06,
             "All arms trained on identical data with the same BIO head except GLiNER "
             "(shaded), which uses prompted spans.\n"
             "Error bars are seed-to-seed sd over 3 training runs where measured. "
             "Tokenizer efficiency (chars/token): "
             "MuRIL 3.31 · IndicBERTv2 3.64 · XLM-R 2.51 · mDeBERTa 2.26 · LFM2.5 0.63.",
             fontsize=7, color=MUTED, ha="left", va="top")
    save(fig, "fig6_architectures")


if __name__ == "__main__":
    print("building figures...")
    fig_divergence()
    fig_inversion()
    fig_tools()
    fig_settings()
    fig_languages()
    fig_architectures()
    print(f"\nall figures -> {OUT}")
