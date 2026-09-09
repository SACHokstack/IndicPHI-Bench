# Gold set specification

What to annotate, in what format, so that a real annotated clinical corpus drops
straight into the existing evaluation harness.

Validate any draft immediately — before annotating the rest:

```bash
./run.sh scripts/eval_gold.py your_file.jsonl --validate-only
```

Then score every tool on it:

```bash
./run.sh scripts/eval_gold.py your_file.jsonl \
    --tools regex,presidio,liquid-pii,gliner-finetuned,encoder-muril
```

## Why this matters

Every number in the study is measured on synthetic documents from one generator. The
one real-text result we have (Naamapadam) is **news**, so it confounds two things:
synthetic-vs-real, and clinical-vs-news. A real *clinical* gold set holds domain
constant and separates them. It is the single asset that would convert the weakest
claim in the paper into the strongest, and **200–500 documents is enough** — the
comparison is between tools on the same documents, not an attempt to train on them.

## Format

JSONL, one document per line, UTF-8.

```json
{
  "document_id": "GOLD-0001",
  "text": "MRN-15FE5B1DAF\nহিতাধিকাৰী Manisha Brahma, 37 / Female",
  "language": "as",
  "doc_type": "discharge_summary",
  "spans": [
    {"start": 0,  "end": 14, "label": "MRN",          "text": "MRN-15FE5B1DAF"},
    {"start": 26, "end": 40, "label": "PATIENT_NAME", "text": "Manisha Brahma"},
    {"start": 42, "end": 44, "label": "AGE",          "text": "37"}
  ]
}
```

| field | required | notes |
|---|---|---|
| `document_id` | yes | unique; any string |
| `text` | yes | the document verbatim, original script |
| `spans` | yes | may be empty `[]` for a document with no PII |
| `language` | recommended | ISO code (`as`, `bn`, `hi`, …); enables per-language results |
| `doc_type` | optional | e.g. `discharge_summary`; enables per-register results |

Span fields:

- `start`, `end` — **Python character offsets** into `text`, end-exclusive, so
  `text[start:end]` is exactly the entity. Not byte offsets, not token indices.
- `label` — one of the 50 labels (`./run.sh -c "from labels import LABEL_TEXT;
  print(sorted(LABEL_TEXT))"`).
- `text` — optional but **strongly recommended**: the validator checks it against the
  offsets and catches drift. An off-by-N offset silently mis-scores every tool and is
  otherwise invisible.

## Annotation rules

These follow the indicphi conventions, so gold numbers stay comparable to the
synthetic ones.

1. **Annotate every occurrence.** A name appearing four times is four spans.
2. **No overlapping spans.** The validator rejects them. For `Kupwara Primary Health
   Centre`, choose one label for the whole string rather than nesting `DISTRICT`
   inside `HOSPITAL_NAME`.
3. **Tight boundaries.** Exclude titles and honorifics (`Dr.`, `Shri`), leading and
   trailing whitespace, and trailing punctuation. Annotate `Priya Venkat`, not
   `Dr. Priya Venkat,`.
4. **Person roles are distinct labels** — `PATIENT_NAME`, `DOCTOR_NAME`,
   `ASHA_WORKER_NAME`, `RELATIVE_NAME`. Use context; if genuinely ambiguous, prefer
   `PATIENT_NAME` and note the document.
5. **Annotate in the original script.** Do not transliterate, normalise, or correct
   spelling — offsets must index the text as written.
6. **Code-mixed text**: annotate the span as it appears, whichever script it is in.
   `Tinsukia Tola জিলা Tinsukia` is normal and should be labelled as written.
7. **Structured IDs**: include the full identifier with its prefix — `MRN-15FE5B1DAF`,
   not `15FE5B1DAF`.

## What makes a useful set

- **200–500 documents.** Enough for tool comparison; more is better but not required.
- **Spread across languages** rather than concentrated in one — that is where the
  interesting variation lives. Even 20 documents each across 10 languages beats 400 in
  Hindi.
- **Include the India-specific identifiers** (`ABHA_ID`, `BPL_RATION_CARD`,
  `ASHA_WORKER_NAME`, `VILLAGE`, `WARD_NUMBER`). These are exactly what off-the-shelf
  tools have no concept of, so they carry the comparison.
- **Real documents, real messiness** — abbreviations, inconsistent formatting, OCR
  noise. The synthetic corpus is clean; that cleanliness is a suspected reason transfer
  is poor, so a tidy gold set would hide the effect being measured.
- **Two annotators on a 10% overlap**, if at all possible, to report inter-annotator
  agreement. A reviewer will ask, and it also catches schema ambiguity early.

## Before you start annotating

Run the validator on the first 10 documents. Schema problems found at document 10 cost
minutes; found at document 400 they cost the annotation budget.

A fixture in this exact format is at `data/gold/fixture.jsonl` (drawn from the synthetic
eval split) — useful for testing tooling end to end before real data exists.
