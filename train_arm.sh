#!/usr/bin/env bash
# Train one encoder arm and score it against everything else.
#
#   ./train_arm.sh <name> <hf-repo-or-path> [batch] [max_len]
#
# Examples:
#   ./train_arm.sh indicbert2 ai4bharat/IndicBERTv2-MLM-only
#   ./train_arm.sh xlmr       FacebookAI/xlm-roberta-base
#   ./train_arm.sh mdeberta   microsoft/mdeberta-v3-base
#   ./train_arm.sh murillarge google/muril-large-cased 4
#
# --head-norm is always on: it is inert for well-scaled backbones (verified on
# LFM2.5, 0.64% vs 0.72%, overlapping CIs) and essential for small-scale ones like
# MuRIL, so keeping it fixed removes it as a variable across arms.

set -uo pipefail
cd "$(dirname "$0")"

NAME="${1:?usage: ./train_arm.sh <name> <repo> [batch] [max_len]}"
REPO="${2:?usage: ./train_arm.sh <name> <repo> [batch] [max_len]}"
BATCH="${3:-8}"
MAXLEN="${4:-512}"
GPU="${GPU:-0}"
EPOCHS="${EPOCHS:-3}"
mkdir -p logs "results_arm/$NAME"

LOCK=logs/arm_${NAME}.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "Arm '$NAME' already running. Watch: tail -f logs/arm_${NAME}.log"; exit 1
fi

LOG=logs/arm_${NAME}.log
OUT=models/encoder-${NAME}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
echo "[$(date '+%m-%d %H:%M')] GPU $GPU: ${free} MiB free"
MINFREE="${MINFREE:-8000}"
if [[ "$free" -lt "$MINFREE" ]]; then
  echo "Not enough free memory on GPU $GPU:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; exit 1
fi

: > "$LOG"
echo "[$(date '+%m-%d %H:%M')] training $NAME <- $REPO (batch $BATCH, max_len $MAXLEN)"
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/train_encoder.py \
  --base-model "$REPO" --output-dir "$OUT" \
  --epochs "$EPOCHS" --batch-size "$BATCH" --max-len "$MAXLEN" \
  --head-norm --eval-limit 500 >> "$LOG" 2>&1
RC=$?
echo "[$(date '+%m-%d %H:%M')] training rc=$RC"

# The encoder body loads from a prefixed checkpoint; a mismatch yields a silently
# random model that still trains to a plausible loss. Refuse to score that.
if ! grep -qE "tensors match the checkpoint \(100%\)" "$LOG"; then
  echo "WARNING: weight verification did not report 100% -- results are suspect"
  grep -E "weight check|no local safetensors" "$LOG" | tail -2
fi
grep -qi "out of memory" "$LOG" && echo "WARNING: CUDA OOM appeared in log"
[[ "$RC" -ne 0 ]] && { echo "FAILED:"; tail -25 "$LOG"; exit 1; }

# --- synthetic benchmark, full 23-language eval split -----------------------
echo "[$(date '+%m-%d %H:%M')] scoring on the synthetic eval set"
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/analyze.py --limit 0 \
  --out-dir "results_arm/$NAME" --primary encoder-muril --bootstrap 2000 \
  --muril "$OUT/final" \
  --tools regex,gliner-finetuned,encoder-lfm,encoder-muril \
  >> logs/arm_${NAME}_synth.log 2>&1
echo "  rc=$?  (this arm appears as 'encoder-muril' in that table)"

# --- real-text transfer, the number that actually separated the models ------
echo "[$(date '+%m-%d %H:%M')] scoring real-text transfer (Naamapadam)"
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/eval_naamapadam.py \
  --langs hi,ta,or,as,bn,ml,mr,pa,te,kn,gu --limit 400 \
  --tools encoder-muril --muril "$OUT/final" \
  --out results_full/naamapadam_${NAME}.json \
  >> logs/arm_${NAME}_transfer.log 2>&1
echo "  rc=$?"

echo
echo "================ $NAME ================"
grep -E "^encoder-muril" logs/arm_${NAME}_synth.log | tail -2
sed -n '/PER: group-labelled recall/,$p' logs/arm_${NAME}_transfer.log | head -4
echo "compare: MuRIL synth 0.45% leak / 30.7% real PER  |  LFM 0.64% / 0.3%"
