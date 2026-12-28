# Decision rules, fixed before any NandiBERT result existed

Written: 2026-12-25 23:18:03 IST. At this moment no NandiBERT model had been
trained or scored on this machine.

## The number that decides

**Person recall on real text**: of the 2,564 person names in the Naamapadam test
sentences (11 languages, first 400 sentences each), the share touched by any flag, whatever
its label. It is `detect_any` pooled over all names, as in `seed_report.per_recall`.

**flagged_outside_gold**: of all non-space characters outside the human-marked
person/place/organisation spans, the share the model flagged, pooled over the 11 languages.
It catches a model that finds names by flagging everything.

## Verdict, for each model size separately

- **Clear win**: NandiBERT's worst seed beats MuRIL's best seed, AND its average
  flagged_outside_gold is at most 1.5x MuRIL's average.
- **Clear loss**: NandiBERT's best seed is below MuRIL's worst seed.
- **Too close to call**: anything else.
- Setups A and B are judged separately. If their verdicts differ, the size is called **mixed**.

## Details settled in advance

- Seeds: 42, 1, 2 for every arm. Averages are plain means over the three seeds.
- MuRIL baseline: the saved seed-1 and seed-2 models no longer exist, so all three MuRIL
  seeds are retrained here and those numbers are used. The earlier scores (31.8%, 28.2%,
  35.2%) are shown for reference. If using them instead would change a verdict, the report
  must say so.
- MuRIL always uses --head-norm. It is the same baseline for setups A and B.
- "Beats" and "below" are strict. A tie is not a win or a loss.
- If a run fails for good, that setup is "incomplete". No win or loss on fewer than 3 seeds.
- Settings are fixed in advance and nothing is tuned after seeing a score.
- Synthetic leakage, labelled-as-person recall, per-language results and experiment C are
  reported but do not affect the verdict.
