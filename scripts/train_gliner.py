"""Fine-tune GLiNER on the indicphi Indic clinical PII/PHI data.

Starts from a multilingual PII checkpoint so the zero-shot form of the *same* model
is a fair baseline in the comparison — the delta then isolates what fine-tuning on
Indic clinical text buys you.

Usage:
    python scripts/train_gliner.py --smoke                        # sanity check, 1 GPU
    torchrun --nproc_per_node=2 scripts/train_gliner.py --epochs 3   # both GPUs (DDP)

Under DDP, --batch-size is *per GPU*, so the effective batch is
batch_size * n_gpus * grad_accum. --effective-batch keeps that constant as you change
GPU count, so the learning rate stays valid across launch configurations.
"""

import argparse
import json
import os
import random
from pathlib import Path

import torch
from gliner import GLiNER
from gliner.training import Trainer, TrainingArguments

from labels import LABEL_TEXT

ROOT = Path(__file__).resolve().parent.parent


def enable_grad_checkpointing(model):
    """Turn on gradient checkpointing for the transformer encoder inside GLiNER.

    GLiNER's top-level module is a plain nn.Module, so Trainer's
    `gradient_checkpointing=True` fails on it. The backbone underneath is a normal
    HF PreTrainedModel, so enable it there. use_reentrant=False is required for the
    non-reentrant autograd path to cooperate with DDP.
    """
    from transformers import PreTrainedModel

    for name, mod in model.named_modules():
        if isinstance(mod, PreTrainedModel) and getattr(
            mod, "supports_gradient_checkpointing", False
        ):
            mod.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            print(f"gradient checkpointing enabled on {name} ({type(mod).__name__})")
            return True
    print("WARNING: no checkpointable encoder found; continuing without it")
    return False


def build_collator(model):
    """Pick the collator matching this checkpoint's processor.

    gliner >=0.2 ships one collator per architecture (uni/bi-encoder x span/token)
    instead of a single DataCollator, and the correct one is determined by the
    processor the checkpoint loaded. The class names are parallel
    (UniEncoderSpanProcessor -> UniEncoderSpanDataCollator), so derive it rather than
    hard-coding one and silently mis-batching on a different base model.
    """
    from gliner.data_processing import collator as collator_mod

    processor_name = type(model.data_processor).__name__
    collator_name = processor_name.replace("Processor", "DataCollator")
    cls = getattr(collator_mod, collator_name, None)
    if cls is None:
        raise RuntimeError(
            f"no collator {collator_name} for processor {processor_name}; "
            f"available: {[n for n in dir(collator_mod) if n.endswith('DataCollator')]}"
        )
    print(f"processor={processor_name} -> collator={collator_name}")
    return cls(model.config, data_processor=model.data_processor, prepare_labels=True)


def load_split(path, limit=None):
    """Load rebuilt GLiNER data and rewrite labels into their natural-language form."""
    with open(path, encoding="utf-8") as fh:
        records = json.load(fh)
    if limit:
        random.Random(0).shuffle(records)
        records = records[:limit]
    for rec in records:
        rec["ner"] = [[s, e, LABEL_TEXT[lbl]] for s, e, lbl in rec["ner"] if lbl in LABEL_TEXT]
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="urchade/gliner_multi_pii-v1")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--output-dir", default=str(ROOT / "models" / "gliner-indicphi"))
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch-size", type=int, default=8, help="per GPU")
    ap.add_argument("--effective-batch", type=int, default=32,
                    help="global batch; grad-accum is derived so this holds under any GPU count")
    ap.add_argument("--lr-encoder", type=float, default=1e-5)
    ap.add_argument("--lr-others", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--ddp-find-unused", default="true",
                    help="GLiNER can leave params unused in a step; set false for speed if stable")
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="trade ~30%% speed for a large activation-memory saving")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap training chunks (throughput benchmarking / quick runs)")
    ap.add_argument("--smoke", action="store_true", help="tiny run to validate the pipeline")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_main = local_rank in (-1, 0)

    data_dir = Path(args.data_dir)
    limit = 500 if args.smoke else (args.limit or None)
    train_data = load_split(data_dir / "gliner_train_fixed.json", limit)
    eval_data = load_split(data_dir / "gliner_eval_fixed.json", 100 if args.smoke else None)
    if args.smoke:
        args.epochs = 1

    # Hold the global batch constant regardless of how many GPUs we launch on.
    grad_accum = max(1, args.effective_batch // (args.batch_size * world_size))

    if is_main:
        print(f"train chunks: {len(train_data):,}   eval chunks: {len(eval_data):,}")
        print(f"world_size={world_size}  per-gpu batch={args.batch_size}  "
              f"grad_accum={grad_accum}  effective batch={args.batch_size*world_size*grad_accum}")

    if torch.cuda.is_available():
        device = f"cuda:{local_rank}" if local_rank >= 0 else "cuda"
    else:
        device = "cpu"
    model = GLiNER.from_pretrained(args.base_model)
    model.config.max_len = args.max_len
    model = model.to(device)
    if args.grad_checkpointing:
        enable_grad_checkpointing(model)

    collator = build_collator(model)

    # bf16 needs Ampere or newer; fall back to fp16 elsewhere.
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.lr_encoder,
        others_lr=args.lr_others,
        weight_decay=0.01,
        others_weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=args.epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        logging_steps=50,
        dataloader_num_workers=2 if world_size > 1 else 4,
        ddp_find_unused_parameters=(args.ddp_find_unused.lower() == "true") if world_size > 1 else None,
        bf16=bf16,
        fp16=not bf16 and device == "cuda",
        report_to="none",
        # GLiNER samples negative label prompts each step; this keeps the model from
        # collapsing onto "everything is an entity" given 50 always-present types.
        focal_loss_alpha=0.75,
        focal_loss_gamma=2,
    )

    # transformers renamed `tokenizer` to `processing_class` in v5; support both so
    # this runs on either major version.
    import inspect

    tok_kwarg = (
        "processing_class"
        if "processing_class" in inspect.signature(Trainer.__init__).parameters
        else "tokenizer"
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        data_collator=collator,
        **{tok_kwarg: model.data_processor.transformer_tokenizer},
    )

    trainer.train()

    # Only rank 0 writes, and it unwraps DDP so the checkpoint is a plain GLiNER model.
    if is_main:
        final = Path(args.output_dir) / "final"
        to_save = getattr(trainer.model, "module", trainer.model)
        to_save.save_pretrained(str(final))
        print(f"\nsaved fine-tuned model -> {final}")


if __name__ == "__main__":
    main()
