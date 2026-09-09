#!/usr/bin/env bash
# Train LFM2.5-Encoder-350M on indicphi, then score every model together.
#
#   nohup setsid ./train_350m.sh > logs/run350.out 2>&1 &
#
# Settings are measured on this box (2x RTX 3060, 12GB):
#   batch 4, no gradient checkpointing -> 6.99 samples/s   <- fastest that fits
#   batch 6 / 8 at max_len 1024        -> CUDA OOM
#   batch 8 + checkpointing            -> 5.95 samples/s   (fits, but slower)
# max_len 1024 matches the 230M run so the two encoders are comparable.

set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs results

LOCK=logs/run350.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "A 350M run is already in progress. Watch: tail -f logs/encoder350_train.log"
  exit 1
fi

BASE=models/LFM2.5-Encoder-350M
OUT=models/encoder350-indicphi
LOG=logs/encoder350_train.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPU="${GPU:-1}"
EPOCHS="${EPOCHS:-3}"
BATCH="${BATCH:-4}"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
: > "$LOG"

say "training $BASE  epochs=$EPOCHS batch=$BATCH gpu=$GPU"
START=$SECONDS
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/train_encoder.py \
  --base-model "$BASE" --output-dir "$OUT" \
  --epochs "$EPOCHS" --batch-size "$BATCH" --max-len 1024 --eval-limit 500 \
  >> "$LOG" 2>&1
RC=$?
say "training exited rc=$RC after $(( (SECONDS-START)/60 )) min"

# The encoder body is loaded from a checkpoint whose tensors are prefixed, and a
# mismatch yields a silently random model that trains to a plausible-looking loss.
# train_encoder.py verifies this and refuses below 90%; surface the result here too.
if ! grep -q "tensors match the checkpoint (100%)" "$LOG"; then
  say "WARNING: weight-load verification did not report 100% -- treat results as suspect"
fi
if grep -qi "out of memory" "$LOG"; then
  say "WARNING: CUDA OOM appeared in the log"
fi

if [[ "$RC" -ne 0 ]]; then
  say "FAILED -- last 25 lines:"; tail -25 "$LOG"; exit 1
fi
say "checkpoint: $OUT/final"

# Re-score everything. Cached predictions are reused for tools that have not changed;
# delete results/preds/ to force a full recompute.
say "scoring all models"
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/analyze.py --limit 2000 \
  --tools regex,presidio,gliner-zeroshot,gliner-finetuned,encoder-lfm,encoder-lfm350 \
  >> logs/analyze350.log 2>&1
say "scoring exited rc=$?"

echo
sed -n '/HEAD TO HEAD/,$p' logs/analyze350.log | grep -vE "UserWarning|processor.py:|batch = "
say "DONE. train=$LOG  scores=logs/analyze350.log  json=results/analysis.json"
