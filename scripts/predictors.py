"""PII detectors under comparison, all exposing the same interface.

Each predictor takes raw document text and returns character-level spans
`[{"start", "end", "label"}]` in the indicphi schema. Working in character space
(not tokens) is what makes the comparison fair: Presidio, regex and GLiNER all
tokenize differently, so tokens are not a common currency but characters are.
"""

import regex

from labels import LABEL_TEXT, PRESIDIO_MAP, TEXT_TO_LABEL

TOKEN_RE = regex.compile(r"[\p{L}\p{M}\p{N}_]+(?:[-_][\p{L}\p{M}\p{N}_]+)*|\S")


def chunk_text(text, max_tokens=350, count=None):
    """Split text into line-aligned windows of <=max_tokens, with char offsets.

    Returns [(chunk_string, char_offset)]. `count` measures a line's length; it must be
    the *model's own* tokenizer, because counting whitespace words instead silently
    under-counts Indic script by 2-3x and the model then truncates the chunk internally,
    dropping the tail of every long document.
    """
    count = count or (lambda s: len(TOKEN_RE.findall(s)))
    lines = text.split("\n")
    chunks, buf, buf_tokens, start = [], [], 0, 0
    pos = 0
    for line in lines:
        n = count(line)
        if buf and buf_tokens + n > max_tokens:
            chunks.append(("\n".join(buf), start))
            buf, buf_tokens, start = [], 0, pos
        buf.append(line)
        buf_tokens += n
        pos += len(line) + 1
    if buf:
        chunks.append(("\n".join(buf), start))
    return chunks


class GLiNERPredictor:
    """GLiNER, either the fine-tuned checkpoint or an off-the-shelf one (zero-shot)."""

    def __init__(self, model_path, labels, threshold=0.5, device="cuda",
                 max_tokens=None, max_len=1024):
        from gliner import GLiNER

        self.model = GLiNER.from_pretrained(model_path).to(device).eval()
        self.prompts = [LABEL_TEXT[l] for l in labels]
        self.threshold = threshold

        # GLiNER spends its sequence budget on the label prompts before any text: 50
        # PII types cost ~204 subword tokens, leaving only ~180 of a default 384 for
        # the document. Average eval documents are ~511 tokens, so the tail of nearly
        # every document was being truncated away. Raise the window (mDeBERTa uses
        # relative positions, so it extrapolates past 512) and size chunks against
        # what is actually left after the prompts.
        self.model.config.max_len = max_len
        self._tok = self.model.data_processor.transformer_tokenizer
        prompt_cost = sum(len(self._tok.tokenize(p)) + 1 for p in self.prompts)
        budget = max_len - prompt_cost - 32  # margin for specials/markers
        self.max_tokens = max_tokens or max(64, budget)
        self._count = lambda s: len(self._tok.tokenize(s))

    def __call__(self, text):
        out = []
        for chunk, offset in chunk_text(text, self.max_tokens, count=self._count):
            for ent in self.model.predict_entities(
                chunk, self.prompts, threshold=self.threshold
            ):
                label = TEXT_TO_LABEL.get(ent["label"])
                if label is None:
                    continue
                out.append(
                    {
                        "start": ent["start"] + offset,
                        "end": ent["end"] + offset,
                        "label": label,
                        "score": ent.get("score", 1.0),
                    }
                )
        return out

    def batch(self, texts):
        return [self(t) for t in texts]


class PresidioPredictor:
    """Microsoft Presidio — the standard open-source PII redaction baseline.

    Presidio is English-first: its NER recogniser is a spaCy English pipeline and most
    of its rule-based recognisers assume Latin script. We give it every advantage we
    reasonably can (its India-specific recognisers are enabled), then report what it
    actually finds. Entities it has no recogniser for simply never fire.
    """

    def __init__(self, language="en", spacy_model="en_core_web_lg"):
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        # Presidio defaults to en_core_web_lg; pin it explicitly so a smaller model
        # can be substituted without silently falling back to a different pipeline.
        provider = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": language, "model_name": spacy_model}],
            }
        )
        self.engine = AnalyzerEngine(nlp_engine=provider.create_engine())
        self.language = language

    def __call__(self, text):
        results = self.engine.analyze(text=text, language=self.language)
        out = []
        for r in results:
            label = PRESIDIO_MAP.get(r.entity_type)
            if label is None:
                continue
            out.append(
                {"start": r.start, "end": r.end, "label": label, "score": r.score}
            )
        return out


# Regex patterns for the structured Indian identifiers. This stands in for the
# "just write regexes" approach teams actually reach for first, and it is a genuinely
# strong baseline on formatted IDs — which is worth showing honestly.
REGEX_RULES = {
    "AADHAAR_NUMBER": r"\b\d{4}[- ]?\d{4}[- ]?\d{4}\b",
    "ABHA_ID": r"\b\d{2}-\d{4}-\d{4}-\d{4}\b",
    "ABHA_ADDRESS": r"\b[\w.\-]+@(?:abdm|sbx)\b",
    "PAN_NUMBER": r"\b[A-Z]{5}\d{4}[A-Z]\b",
    "PHONE_NUMBER": r"(?<!\d)(?:\+91[- ]?)?[6-9]\d{9}(?!\d)",
    "EMAIL_ADDRESS": r"\b[\w.\-]+@[\w\-]+\.[A-Za-z]{2,}\b",
    "IFSC_CODE": r"\b[A-Z]{4}0[A-Z0-9]{6}\b",
    "VOTER_ID": r"\b[A-Z]{3}\d{7}\b",
    "PASSPORT_NUMBER": r"\b[A-PR-WY][0-9]{7}\b",
    "MRN": r"\bMRN-[A-Z0-9]{6,12}\b",
    "HOSPITAL_ID": r"\bHSP-[A-Z]{2}-[A-Z0-9]{4,8}\b",
    "IP_ADDRESS": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "MAC_ADDRESS": r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b",
    "IMEI_NUMBER": r"(?<!\d)\d{15}(?!\d)",
    "URL": r"https?://\S+",
    "PIN_CODE": r"(?<!\d)[1-9]\d{5}(?!\d)",
    "VEHICLE_REGISTRATION": r"\b[A-Z]{2}[- ]?\d{2}[- ]?[A-Z]{1,2}[- ]?\d{4}\b",
    "DRIVING_LICENCE": r"\b[A-Z]{2}\d{2}[- ]?\d{4}\d{7}\b",
}


class RegexPredictor:
    """Pure pattern matching over the structured identifiers."""

    def __init__(self):
        self.rules = [(l, regex.compile(p)) for l, p in REGEX_RULES.items()]

    def __call__(self, text):
        out = []
        for label, pat in self.rules:
            for m in pat.finditer(text):
                out.append(
                    {"start": m.start(), "end": m.end(), "label": label, "score": 1.0}
                )
        return out


class EncoderPredictor:
    """BIO token classifier (e.g. LFM2.5) decoded back to character spans.

    Long documents are processed in the same striding windows used at training time,
    and predictions from overlapping windows are merged; a span found in either window
    survives, so an entity split by a boundary is not lost.
    """

    def __init__(self, model_dir, base_model=None, device="cuda", max_len=1024, stride=128):
        import json as _json
        import sys
        from pathlib import Path as _Path

        import torch

        sys.path.insert(0, str(_Path(__file__).resolve().parent))
        from train_encoder import EncoderForTokenClassification
        from transformers import AutoTokenizer

        model_dir = _Path(model_dir)
        self.bio = _json.loads((model_dir / "bio_labels.json").read_text())
        meta = _json.loads((model_dir / "meta.json").read_text())
        base = base_model or meta["base_model"]

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.model = EncoderForTokenClassification(
            base, len(self.bio), head_norm=meta.get("head_norm", False),
            mlm_head=meta.get("mlm_head", False),
        )
        state = torch.load(model_dir / "model.pt", map_location="cpu")
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.device = device
        self.max_len = max_len
        self.stride = stride
        self.torch = torch

    def __call__(self, text):
        torch = self.torch
        enc = self.tokenizer(
            text, return_offsets_mapping=True, truncation=True,
            max_length=self.max_len, stride=self.stride,
            return_overflowing_tokens=True, padding=True, return_tensors="pt",
        )
        with torch.no_grad():
            logits = self.model(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
            )["logits"]
        probs = logits.softmax(-1)
        conf, pred = probs.max(-1)

        spans = []
        for w in range(pred.shape[0]):
            offsets = enc["offset_mapping"][w].tolist()
            cur = None
            for t, (cs, ce) in enumerate(offsets):
                if cs == ce:
                    continue
                tag = self.bio[pred[w, t].item()]
                score = conf[w, t].item()
                if tag == "O":
                    if cur:
                        spans.append(cur)
                        cur = None
                    continue
                pos, label = tag.split("-", 1)
                if pos == "B" or cur is None or cur["label"] != label:
                    if cur:
                        spans.append(cur)
                    cur = {"start": cs, "end": ce, "label": label, "score": score}
                else:
                    cur["end"] = ce
                    cur["score"] = min(cur["score"], score)
            if cur:
                spans.append(cur)

        # This tokenizer's offsets include the space preceding a word, so a decoded
        # span starts one character early. That is a tokenizer artifact, not a real
        # boundary disagreement, and it would deflate strict (exact-match) F1 against
        # tools that do not have it -- so trim to the actual entity text.
        for s in spans:
            while s["start"] < s["end"] and text[s["start"]].isspace():
                s["start"] += 1
            while s["end"] > s["start"] and text[s["end"] - 1].isspace():
                s["end"] -= 1
        spans = [s for s in spans if s["end"] > s["start"]]

        # Windows overlap by `stride`, so the same entity can be emitted twice.
        merged = []
        for s in sorted(spans, key=lambda x: (x["start"], x["end"])):
            if merged and s["label"] == merged[-1]["label"] and s["start"] <= merged[-1]["end"]:
                merged[-1]["end"] = max(merged[-1]["end"], s["end"])
            else:
                merged.append(s)
        return merged


class LiquidPIIPredictor:
    """LiquidAI/LFM2.5-Encoder-350M-PII-Detector — an off-the-shelf multilingual PII model.

    Uses the repo's own `pii_hybrid_decode.predict`, so the model is run exactly as its
    authors intend (BIOES decode plus their hybrid rule pass) rather than through a
    reimplementation that might understate it.

    Its 27-type taxonomy is mapped onto the indicphi schema via LIQUID_PII_MAP; types
    with no indicphi counterpart are dropped. This is a zero-shot arm: it has not seen
    indicphi, so it belongs beside presidio and gliner-zeroshot, not beside the
    fine-tuned models.
    """

    def __init__(self, model_dir, device="cuda", max_chars=4000):
        import importlib.util
        import sys
        from pathlib import Path as _Path

        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        from labels import LIQUID_PII_MAP

        model_dir = str(_Path(model_dir))
        sys.path.insert(0, model_dir)
        spec = importlib.util.spec_from_file_location(
            "pii_hybrid_decode", model_dir + "/pii_hybrid_decode.py"
        )
        self.hd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.hd)

        self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.model = AutoModelForTokenClassification.from_pretrained(
            model_dir, trust_remote_code=True
        ).to(device).eval()
        self.map = LIQUID_PII_MAP
        self.max_chars = max_chars

    def __call__(self, text):
        # The helper takes a whole string; split very long documents on line boundaries
        # so a single call does not exceed the model's window.
        pieces, buf, start, pos = [], [], 0, 0
        for line in text.split("\n"):
            if buf and pos - start + len(line) > self.max_chars:
                pieces.append(("\n".join(buf), start))
                buf, start = [], pos
            buf.append(line)
            pos += len(line) + 1
        if buf:
            pieces.append(("\n".join(buf), start))

        out = []
        for chunk, offset in pieces:
            for s in self.hd.predict(chunk, self.tok, self.model):
                label = self.map.get(s["type"])
                if label is None:
                    continue
                out.append({
                    "start": s["start"] + offset,
                    "end": s["end"] + offset,
                    "label": label,
                    "score": s.get("score", 1.0),
                })

        # The hybrid decode can emit the same characters under two types (e.g. a number
        # as both contact.phone and identity.national_id). Keep one span per region per
        # label, preferring the longer match.
        out.sort(key=lambda s: (s["start"], -(s["end"] - s["start"])))
        kept = []
        for s in out:
            if any(k["label"] == s["label"] and s["start"] < k["end"] and s["end"] > k["start"]
                   for k in kept):
                continue
            kept.append(s)
        return kept
