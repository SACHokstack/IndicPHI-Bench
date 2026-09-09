#!/usr/bin/env bash
# Train MuRIL (Indic-pretrained BERT) as the tokenizer-efficiency arm.
#
#   nohup setsid ./train_muril.sh > logs/muril.out 2>&1 &
#
# --head-norm is REQUIRED here: MuRIL emits hidden states with std ~0.02 against
# LFM2.5's ~1.37, so an un-normalised linear head gets ~68x smaller gradients and
# sits at chance loss (ln 101 = 4.615). With the norm it reaches eval_loss 0.86 on
# the same slice.

set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs results

# One run at a time: setsid detaches, so a shell prints "Done" immediately and it is
# easy to launch twice. Two runs on one GPU exhaust its memory and both die.
LOCK=logs/muril.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "A MuRIL run is already in progress. Watch: tail -f logs/muril_train.log"
  echo "Stop it with: pkill -f train_encoder.py"
  exit 1
fi

GPU="${GPU:-0}"          # GPU 0 is idle; GPU 1 carries the desktop
EPOCHS="${EPOCHS:-3}"
BATCH="${BATCH:-8}"
LOG=logs/muril_train.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
echo "[$(date +%H:%M:%S)] GPU $GPU has ${free} MiB free"
if [[ "$free" -lt 8000 ]]; then
  echo "Only ${free} MiB free on GPU $GPU -- something else is using it. Check:"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv
  exit 1
fi

: > "$LOG"
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/train_encoder.py \
  --base-model google/muril-base-cased --output-dir models/encoder-muril \
  --epochs "$EPOCHS" --batch-size "$BATCH" --max-len 512 --head-norm \
  --eval-limit 500 >> "$LOG" 2>&1
RC=$?
echo "[$(date +%H:%M:%S)] training exited rc=$RC"

if grep -qi "out of memory" "$LOG"; then echo "WARNING: CUDA OOM in log"; fi
if [[ "$RC" -ne 0 ]]; then echo "FAILED -- last 20 lines:"; tail -20 "$LOG"; exit 1; fi

echo "[$(date +%H:%M:%S)] scoring all models"
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/analyze.py --limit 2000 \
  --tools regex,presidio,gliner-zeroshot,liquid-pii,gliner-finetuned,encoder-lfm,encoder-lfm350,encoder-muril \
  >> logs/analyze_muril.log 2>&1
echo "[$(date +%H:%M:%S)] scoring rc=$?"
sed -n '/HEAD TO HEAD/,$p' logs/analyze_muril.log | grep -vE "UserWarning|processor.py:|batch = "
