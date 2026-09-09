"""LLM-as-PII-extractor arm.

Frontier LLMs are the obvious 2026 baseline, and the interesting question is whether
they handle native-script Indic clinical PII. This adapter puts them on exactly the same
footing as every other tool: same documents, same 50-label schema, same character-level
metrics.

Design decisions that matter for fairness:

  * The model is asked for the *exact substring* plus a label, and offsets are recovered
    by searching the document. Asking an LLM for character indices directly is a known
    failure mode -- they cannot count characters reliably, and scoring that would measure
    arithmetic rather than PII detection.
  * Each occurrence is matched once, left to right, so a name appearing three times is
    credited three times rather than collapsing to one span.
  * Every response is cached by (model, prompt-version, document) so a re-run or a
    crash costs nothing. The API is the expensive part; nothing else here is.
  * JSON-only response, with all 50 labels supplied so the taxonomy is not guessed.
    Temperature is left at the model's default: gpt-5-nano rejects any other value, so
    this arm is sampled rather than greedy and its output is not deterministic the way
    every other tool here is. The cache fixes a given run in place, but a re-run with a
    cleared cache can differ.

The key is read from OPENAI_API_KEY or a local .env; it is never logged or printed.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from labels import LABEL_TEXT  # noqa: E402

PROMPT_VERSION = "v1"

SYSTEM = """You are a PII/PHI detection system for Indian clinical documents.
The text may be in any Indic language and script (Assamese, Bengali, Hindi, Tamil,
Malayalam, Odia, Punjabi, Telugu, Kannada, Gujarati, Marathi, Manipuri, Santali,
Bodo, Konkani, Maithili, Dogri, Kashmiri, Sindhi, Nepali, Sanskrit, Urdu) or English,
often mixed within one document.

Find EVERY piece of personally identifying or protected health information.
Return ONLY a JSON object of the form:
  {"entities": [{"text": "<exact substring copied from the document>", "type": "<LABEL>"}]}

Rules:
- "text" must be copied EXACTLY from the document, character for character. Do not
  translate, transliterate, normalise or re-spell it.
- List every occurrence separately, including repeats.
- Use only labels from the provided list.
- If nothing is found, return {"entities": []}."""


def load_key():
    """OPENAI_API_KEY from the environment, else a local .env. Never logged."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        envf = ROOT / ".env"
        if envf.exists():
            for line in envf.read_text().splitlines():
                if line.startswith("OPENAI_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
    return key


def build_user_prompt(text):
    labels = ", ".join(sorted(LABEL_TEXT))
    return f"Labels:\n{labels}\n\nDocument:\n<<<\n{text}\n>>>\n\nJSON:"


def find_spans(text, entities):
    """Map returned substrings back to character offsets, one match per occurrence."""
    used = []
    out = []
    for ent in entities:
        frag = (ent.get("text") or "").strip()
        label = (ent.get("type") or "").strip().upper()
        if not frag or label not in LABEL_TEXT:
            continue
        start = 0
        while True:
            i = text.find(frag, start)
            if i < 0:
                break
            span = (i, i + len(frag))
            if not any(span == u for u in used):
                used.append(span)
                out.append({"start": span[0], "end": span[1], "label": label,
                            "score": 1.0})
                break
            start = i + 1
    return out


class LLMPredictor:
    """OpenAI chat model as a PII extractor, with an on-disk response cache."""

    def __init__(self, model, cache_dir=None, max_retries=4, temperature=None):
        from openai import OpenAI

        key = load_key()
        if not key:
            raise RuntimeError(
                "no OPENAI_API_KEY in environment or .env — export it, or write "
                "OPENAI_API_KEY=sk-... to Project_Indic_Paper/.env (chmod 600)"
            )
        self.client = OpenAI(api_key=key)
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.cache_dir = Path(cache_dir or (ROOT / "results_llm" / "cache" / model))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.cached = 0
        self.in_tokens = 0
        self.out_tokens = 0

    def _key(self, text):
        h = hashlib.sha256(
            f"{self.model}|{PROMPT_VERSION}|{text}".encode("utf-8")
        ).hexdigest()[:32]
        return self.cache_dir / f"{h}.json"

    def __call__(self, text):
        cpath = self._key(text)
        if cpath.exists():
            self.cached += 1
            return find_spans(text, json.loads(cpath.read_text()).get("entities", []))

        payload, ok = {"entities": []}, False
        for attempt in range(self.max_retries):
            try:
                # Some models (gpt-5-nano) reject any temperature but the default,
                # so it is only sent when explicitly requested. Note this means the
                # arm is sampled at the model's default temperature, not greedy --
                # unlike every other tool here, its output is not deterministic.
                kw = {}
                if self.temperature is not None:
                    kw["temperature"] = self.temperature
                resp = self.client.chat.completions.create(
                    model=self.model,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": build_user_prompt(text)},
                    ],
                    **kw,
                )
                self.calls += 1
                u = getattr(resp, "usage", None)
                if u:
                    self.in_tokens += getattr(u, "prompt_tokens", 0) or 0
                    self.out_tokens += getattr(u, "completion_tokens", 0) or 0
                raw = resp.choices[0].message.content or "{}"
                payload = json.loads(raw)
                if not isinstance(payload, dict) or "entities" not in payload:
                    payload = {"entities": payload if isinstance(payload, list) else []}
                ok = True
                break
            except Exception as exc:  # rate limit, transient 5xx, bad JSON
                if attempt == self.max_retries - 1:
                    print(f"    [{self.model}] giving up on a document: "
                          f"{type(exc).__name__}", flush=True)
                    payload = {"entities": []}
                else:
                    time.sleep(2 ** attempt)

        # Never cache a failure: a transient 400/429 would otherwise be frozen in as
        # "this document has no PII" and silently depress the score on every re-run.
        if ok:
            cpath.write_text(json.dumps(payload))
        return find_spans(text, payload.get("entities", []))


# --------------------------------------------------------------------- estimating
def estimate(docs, model_hint="gpt-4o-mini"):
    """Token/cost estimate without calling the API."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        count = lambda s: len(enc.encode(s))
        how = "tiktoken o200k_base"
    except Exception:
        # Indic script is ~1 token per 1-2 chars for GPT tokenizers; 1.5 is conservative
        count = lambda s: int(len(s) / 1.5)
        how = "approximate (tiktoken unavailable)"

    sys_t = count(SYSTEM)
    lbl_t = count(", ".join(sorted(LABEL_TEXT)))
    tot_in = 0
    for d in docs:
        tot_in += sys_t + lbl_t + count(d["text"]) + 40
    est_out = int(sum(len(d["gold"]) for d in docs) * 18)  # ~18 tok per returned entity

    print(f"  token counting: {how}")
    print(f"  documents         : {len(docs):,}")
    print(f"  input tokens      : {tot_in:,}")
    print(f"  output tokens (est): {est_out:,}")
    print()
    print(f"  {'$/1M in':>9} {'$/1M out':>9}   estimated cost")
    print("  " + "-" * 46)
    # Indicative public rates; the script does not know current prices, so these are
    # labelled as illustrative and the token counts above are the real output.
    for name, pin, pout in [("cheap tier", 0.15, 0.60),
                            ("mid tier", 2.50, 10.00),
                            ("frontier", 10.00, 30.00)]:
        cost = tot_in / 1e6 * pin + est_out / 1e6 * pout
        print(f"  {pin:>9.2f} {pout:>9.2f}   ${cost:>8.2f}   ({name})")
    print("\n  Rates above are illustrative — check current pricing for your model.")
    print("  Token counts are the reliable part of this estimate.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--eval-file", default=str(ROOT / "indicphi" / "eval.jsonl"))
    ap.add_argument("--estimate", action="store_true",
                    help="count tokens and stop; makes no API calls")
    ap.add_argument("--list-models", action="store_true")
    args = ap.parse_args()

    from evaluate import load_eval

    if args.list_models:
        from openai import OpenAI
        key = load_key()
        if not key:
            print("set OPENAI_API_KEY in the environment or .env first")
            return
        ids = sorted(m.id for m in OpenAI(api_key=key).models.list())
        for i in ids:
            if re.match(r"^(gpt|o\d)", i):
                print(" ", i)
        return

    docs = load_eval(args.eval_file, args.limit or None)
    print(f"loaded {len(docs)} docs, {sum(len(d['gold']) for d in docs):,} gold spans\n")
    estimate(docs, args.model)


if __name__ == "__main__":
    main()
