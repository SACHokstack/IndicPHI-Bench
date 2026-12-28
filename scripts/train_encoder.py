"""Fine-tune a bidirectional encoder as a BIO token classifier on indicphi.

A different paradigm from GLiNER, which is the point of the comparison:

  GLiNER    label prompts + span scoring. The label set is text, so it can be changed
            at inference and it generalises to unseen types.
  encoder   a fixed classification head over 2N+1 BIO tags. No prompting, no unseen
            types, but a much simpler and faster decode.

The script is base-model agnostic (--base-model), because the interesting question is
how much of the difference is the *paradigm* and how much is the *pretraining*. LFM2.5
exposes only AutoModel/AutoModelForMaskedLM, so the token-classification head is built
here rather than relying on AutoModelForTokenClassification.

Long documents are handled with a striding window: an entity cut by a window boundary
is still seen whole in the neighbouring window.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import (AutoConfig, AutoModel, AutoModelForMaskedLM, AutoTokenizer,
                          Trainer, TrainingArguments)

from labels import LABEL_TEXT

ROOT = Path(__file__).resolve().parent.parent
PII_LABELS = sorted(LABEL_TEXT)
BIO = ["O"] + [f"{p}-{l}" for l in PII_LABELS for p in ("B", "I")]
LABEL2ID = {t: i for i, t in enumerate(BIO)}


def load_encoder(base_model, with_mlm_head=False):
    """Load the pretrained encoder body, verifying the weights actually arrived.

    LFM2.5 ships a checkpoint whose tensors are all prefixed `lfm2.` -- the attribute
    name the MaskedLM wrapper stores the body under. Calling AutoModel (the body class)
    therefore matches nothing and silently returns a randomly initialised network, which
    trains happily and produces garbage. Load the head class and take its base_model, so
    the prefix lines up, then assert against the checkpoint that it really did load.

    with_mlm_head also returns the MaskedLM model's pretrained `head` module
    (dense -> act -> norm in NandiBERT), as (encoder, head).
    """
    if with_mlm_head:  # no AutoModel fallback: without the MLM class there is no head
        full = AutoModelForMaskedLM.from_pretrained(
            base_model, trust_remote_code=True, dtype=torch.float32
        )
        if getattr(full, "head", None) is None:
            raise RuntimeError(f"--mlm-head: {base_model} has no `head` module")
        verify_pretrained(full.base_model, base_model, full.base_model_prefix + ".")
        verify_pretrained(full.head, base_model, "head.")
        return full.base_model, full.head

    prefix = ""
    try:
        full = AutoModelForMaskedLM.from_pretrained(
            base_model, trust_remote_code=True, dtype=torch.float32
        )
        encoder = full.base_model
        prefix = full.base_model_prefix + "."
    except Exception as exc:  # encoders with no MLM head
        print(f"  MaskedLM load failed ({exc}); falling back to AutoModel")
        encoder = AutoModel.from_pretrained(
            base_model, trust_remote_code=True, dtype=torch.float32
        )

    verify_pretrained(encoder, base_model, prefix)
    return encoder


def verify_pretrained(encoder, base_model, prefix=""):
    """Fail loudly if the encoder body is random rather than pretrained.

    `prefix` names the module's own keys in the checkpoint. NandiBERT has both
    `model.norm.weight` and `head.norm.weight`, which collide once unwrapped.
    """
    import glob

    from safetensors import safe_open

    files = glob.glob(str(Path(base_model) / "*.safetensors"))
    if not files:
        print("  (no local safetensors to verify against; skipping check)")
        return

    ckpt = {}
    for f in files:
        with safe_open(f, "pt") as fh:
            for k in fh.keys():
                ckpt[k] = f, k
                # load_encoder() unwraps the MLM head (.base_model), dropping the
                # leading module (bert./roberta./lfm2./model.). Index the
                # unwrapped names too so locally-adapted checkpoints verify.
                if "." in k:
                    ckpt.setdefault(k.split(".", 1)[1], (f, k))
            for k in fh.keys():
                if prefix and k.startswith(prefix):
                    ckpt[k[len(prefix):]] = f, k

    state = dict(encoder.named_parameters())
    checked = matched = 0
    for name, param in state.items():
        if name not in ckpt:
            continue
        f, key = ckpt[name]
        with safe_open(f, "pt") as fh:
            ref = fh.get_tensor(key)
        checked += 1
        if ref.shape == param.shape and torch.allclose(
            ref.float()[:1].flatten()[:64], param.detach().float()[:1].flatten()[:64], atol=1e-5
        ):
            matched += 1

    if checked == 0:
        raise RuntimeError(
            "none of the encoder parameters matched checkpoint keys -- the weights were "
            "NOT loaded. Check base_model_prefix / key naming before training."
        )
    frac = matched / checked
    print(f"  weight check: {matched}/{checked} tensors match the checkpoint ({frac:.0%})")
    if frac < 0.9:
        raise RuntimeError(
            f"only {frac:.0%} of encoder weights match the checkpoint -- the model is "
            "mostly randomly initialised. Refusing to train."
        )


class EncoderForTokenClassification(nn.Module):
    """Base encoder + linear BIO head."""

    def __init__(self, base_model, num_labels, dropout=0.1, head_norm=False,
                 mlm_head=False):
        super().__init__()
        self.config = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
        if mlm_head:
            # The classifier reads the pretrained MLM head's output, which ends in its
            # own norm: no extra LayerNorm, no dropout.
            if head_norm:
                raise ValueError("mlm_head and head_norm are alternatives; pick one")
            dropout = 0.0
            self.encoder, self.mlm_head = load_encoder(base_model, with_mlm_head=True)
        else:
            self.encoder, self.mlm_head = load_encoder(base_model), None
        hidden = getattr(self.config, "hidden_size", None) or self.config.block_dim
        # Backbones differ wildly in output scale -- LFM2.5 emits std ~1.37, MuRIL
        # ~0.02. A fixed linear head on 0.02-scale features gets ~68x smaller
        # gradients and barely trains, so without normalisation this architecture
        # silently favours whichever encoder happens to have large activations.
        # LayerNorm makes the head scale-invariant, which is what makes a comparison
        # across encoders meaningful.
        self.head_norm = nn.LayerNorm(hidden) if head_norm else None
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)
        self.num_labels = num_labels

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kw):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        if self.mlm_head is not None:
            seq = self.mlm_head(seq)
        if self.head_norm is not None:
            seq = self.head_norm(seq)
        logits = self.classifier(self.dropout(seq))
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss(ignore_index=-100)(
                logits.view(-1, self.num_labels), labels.view(-1)
            )
        return {"loss": loss, "logits": logits} if loss is not None else {"logits": logits}

    def gradient_checkpointing_enable(self, **kw):
        if hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable(**kw)


def encode_document(text, spans, tokenizer, max_len, stride):
    """Tokenize into striding windows and assign BIO labels via character offsets."""
    enc = tokenizer(
        text,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_len,
        stride=stride,
        return_overflowing_tokens=True,
        padding=False,
    )
    # Sort by start so the first token overlapping a span gets B-.
    spans = sorted(spans, key=lambda s: (s["start"], s["end"]))
    windows = []
    for w in range(len(enc["input_ids"])):
        offsets = enc["offset_mapping"][w]
        ids = enc["input_ids"][w]
        labels = []
        for (cs, ce) in offsets:
            if cs == ce:  # special / empty token
                labels.append(-100)
                continue
            tag = "O"
            for s in spans:
                if cs < s["end"] and ce > s["start"]:
                    if s["label"] not in LABEL_TEXT:
                        break
                    tag = ("B-" if cs <= s["start"] else "I-") + s["label"]
                    break
            labels.append(LABEL2ID.get(tag, 0))
        windows.append({"input_ids": ids, "attention_mask": enc["attention_mask"][w],
                        "labels": labels})
    return windows


class WindowDataset(Dataset):
    """Windowed training data, optionally excluding whole document types or domains.

    Excluding a slice at training time and testing on exactly that slice is the
    generalisation probe: same generator, same languages, but a register the model has
    never seen. It separates "learned Indic clinical PII" from "learned this
    generator's phrasing for these 14 templates".
    """

    def __init__(self, path, tokenizer, max_len, stride, limit=None,
                 exclude_doc_types=(), exclude_domains=(), only_doc_types=(),
                 only_domains=(), exclude_languages=()):
        self.rows = []
        skipped = 0
        kept = filtered = 0
        with open(path, encoding="utf-8") as fh:
            for n, line in enumerate(fh):
                if limit and kept >= limit:
                    break
                rec = json.loads(line)
                dt, dom = rec.get("doc_type_id"), rec.get("domain_id")
                if rec.get("document_language_code") in exclude_languages:
                    filtered += 1
                    continue
                if dt in exclude_doc_types or dom in exclude_domains:
                    filtered += 1
                    continue
                if only_doc_types and dt not in only_doc_types:
                    filtered += 1
                    continue
                if only_domains and dom not in only_domains:
                    filtered += 1
                    continue
                kept += 1
                try:
                    self.rows.extend(
                        encode_document(rec["text"], rec["spans"], tokenizer, max_len, stride)
                    )
                except Exception:
                    skipped += 1
        if skipped:
            print(f"  warning: skipped {skipped} documents that failed to encode")
        if filtered:
            print(f"  filtered out {filtered:,} documents, kept {kept:,}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for b in batch:
        d = n - len(b["input_ids"])
        out["input_ids"].append(b["input_ids"] + [pad_id] * d)
        out["attention_mask"].append(b["attention_mask"] + [0] * d)
        out["labels"].append(b["labels"] + [-100] * d)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=str(ROOT / "models" / "LFM2.5-Encoder-230M"))
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer source (HF repo or local dir). Defaults to --base-model. "
                         "Set this when the encoder was adapted to a different tokenizer "
                         "(e.g. MuRIL with indictok-256k via swap_tokenizer.py + mlm_pretrain.py).")
    ap.add_argument("--output-dir", default=str(ROOT / "models" / "encoder-indicphi"))
    ap.add_argument("--train-file", default=str(ROOT / "indicphi" / "train.jsonl"))
    ap.add_argument("--eval-file", default=str(ROOT / "indicphi" / "eval.jsonl"))
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--effective-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval-limit", type=int, default=500)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--exclude-doc-types", default="",
                    help="comma-separated doc_type_id values to hold out of training")
    ap.add_argument("--exclude-languages", default="",
                    help="comma-separated document_language_code values held out of training")
    ap.add_argument("--exclude-domains", default="",
                    help="comma-separated domain_id values to hold out of training")
    ap.add_argument("--seed", type=int, default=42,
                    help="training seed; vary it to measure run-to-run variance")
    ap.add_argument("--no-checkpoints", action="store_true",
                    help="skip per-epoch checkpoints; only the final model is kept "
                         "(saves ~2.7GB per run, which matters for sweeps)")
    ap.add_argument("--head-norm", action="store_true",
                    help="LayerNorm before the classifier; required for backbones whose "
                         "output scale is small (e.g. MuRIL)")
    ap.add_argument("--mlm-head", action="store_true",
                    help="put the pretrained MaskedLM `head` between encoder and "
                         "classifier, dropout 0, instead of --head-norm (NandiBERT's "
                         "model card recommends this for NER)")
    ap.add_argument("--optim", default="adamw_torch",
                    help="HF Trainer optimizer. adafactor uses far less memory "
                         "(needed for 565M+ models on 12GB GPUs)")
    ap.add_argument("--optim-args", default=None,
                    help="extra optimizer kwargs as 'k=v,k=v' (values eval()d). E.g. "
                         "'relative_step=False,scale_parameter=False' to give Adafactor "
                         "a fixed step size from --lr instead of T5-style relative steps")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="train the head (LayerNorm + classifier) only. Decisive probe "
                         "when a transplanted body is suspected of anchoring training; "
                         "also makes Adam fit any model size (frozen params take no "
                         "optimizer states)")
    ap.add_argument("--no-bf16", action="store_true",
                    help="disable bf16 autocast (fp32 throughout). Precision probe: "
                         "isolates whether bf16 forward/backward is corrupting a "
                         "transplanted model's gradients")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.limit, args.eval_limit, args.epochs = 200, 50, 1

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.base_model,
                                              trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.model_max_length is not None and tokenizer.model_max_length > 10000:
        tokenizer.model_max_length = args.max_len

    print(f"BIO tag set: {len(BIO)} tags over {len(PII_LABELS)} PII types")
    print("encoding train...", flush=True)
    excl_lang = tuple(x for x in args.exclude_languages.split(",") if x)
    excl_dt = tuple(x for x in args.exclude_doc_types.split(",") if x)
    excl_dom = tuple(x for x in args.exclude_domains.split(",") if x)
    if excl_dt or excl_dom or excl_lang:
        print(f"holding out languages={excl_lang or '-'} "
              f"doc_types={excl_dt or '-'} domains={excl_dom or '-'}")
    train_ds = WindowDataset(args.train_file, tokenizer, args.max_len, args.stride,
                             args.limit or None,
                             exclude_doc_types=excl_dt, exclude_domains=excl_dom,
                             exclude_languages=excl_lang)
    print("encoding eval...", flush=True)
    eval_ds = WindowDataset(args.eval_file, tokenizer, args.max_len, args.stride,
                            args.eval_limit or None)
    print(f"train windows: {len(train_ds):,}   eval windows: {len(eval_ds):,}")

    model = EncoderForTokenClassification(args.base_model, len(BIO),
                                          head_norm=args.head_norm,
                                          mlm_head=args.mlm_head)
    if args.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
        n_frozen = sum(p.numel() for p in model.encoder.parameters())
        print(f"  encoder frozen ({n_frozen / 1e6:.0f}M params); "
              f"training head only")
    # safetensors refuses non-contiguous tensors, and some BERT-family checkpoints
    # (MuRIL) load with non-contiguous attention weights. Repack now so the first
    # checkpoint save does not fail an hour into the run.
    for param in model.parameters():
        param.data = param.data.contiguous()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params/1e6:.0f}M")

    world = int(os.environ.get("WORLD_SIZE", 1))
    grad_accum = max(1, args.effective_batch // (args.batch_size * world))

    if world == 1 and torch.cuda.device_count() > 1:
        print(
            "\n  WARNING: %d GPUs visible and not launched under torchrun -- HF Trainer\n"
            "  will wrap this in DataParallel, which splits the batch across replicas\n"
            "  and gathers the loss. Reported losses are then not comparable to a\n"
            "  single-GPU run. Pin one GPU:  CUDA_VISIBLE_DEVICES=1 ...\n"
            % torch.cuda.device_count()
        )

    targs = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=args.epochs,
        eval_strategy="epoch",
        save_strategy="no" if args.no_checkpoints else "epoch",
        save_total_limit=1,
        logging_steps=50,
        dataloader_num_workers=4,
        gradient_checkpointing=args.grad_checkpointing,
        bf16=not args.no_bf16 and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported(),
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        optim=args.optim,
        optim_args=args.optim_args,
    )

    class ContiguousTrainer(Trainer):
        """Repack parameters before saving.

        transformers 5 always serialises with safetensors, which rejects
        non-contiguous tensors. Some BERT-family checkpoints (MuRIL) hold
        non-contiguous attention weights, so without this the run dies at the first
        checkpoint -- an hour in, with nothing saved.
        """

        def _save(self, output_dir=None, state_dict=None):
            for param in self.model.parameters():
                param.data = param.data.contiguous()
            return super()._save(output_dir, state_dict)

    trainer = ContiguousTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=lambda b: collate(b, tokenizer.pad_token_id or 0),
    )
    trainer.train()

    out = Path(args.output_dir) / "final"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    tokenizer.save_pretrained(out)
    (out / "bio_labels.json").write_text(json.dumps(BIO))
    (out / "meta.json").write_text(json.dumps({
        "base_model": args.base_model, "tokenizer": args.tokenizer or args.base_model,
        "max_len": args.max_len, "stride": args.stride,
        "epochs": args.epochs, "params_m": round(n_params / 1e6),
        "head_norm": args.head_norm, "mlm_head": args.mlm_head,
        "seed": args.seed, "optim": args.optim,
        "optim_args": args.optim_args, "freeze_encoder": args.freeze_encoder,
        "excluded_doc_types": list(excl_dt), "excluded_domains": list(excl_dom),
        "excluded_languages": list(excl_lang),
    }, indent=2))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
