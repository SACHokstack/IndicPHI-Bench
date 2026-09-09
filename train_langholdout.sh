#!/usr/bin/env bash
# Cross-lingual generalisation: hold five languages out of training entirely.
#
#   nohup setsid ./train_langholdout.sh > logs/langholdout.out 2>&1 &
#
# The five are chosen as a 2x2 that turns the script-coverage observation into a causal
# test. What the model sees at FINE-TUNING is held constant (nothing); what it saw at
# PRETRAINING and whether the SCRIPT appears in other training languages both vary:
#
#   lang  script          in MuRIL pretraining?  script also in training data?
#   as    Bengali         yes                    yes (bn)
#   ta    Tamil           yes                    no  (Tamil script is Tamil-only)
#   mai   Devanagari      no                     yes (hi, mr, ne, kok, doi, sa)
#   mni   Meetei Mayek    no                     no
#   sat   Ol Chiki        no                     no
#
# Prediction if script coverage is what matters: as and mai hold up, sat and mni collapse,
# ta sits in between (pretrained on the script, but no training language shares it).

set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs results_langholdout

LOCK=logs/langholdout.lock; exec 9>"$LOCK"
flock -n 9 || { echo "language holdout already running"; exit 1; }

HOLD="${HOLD:-as,ta,mai,mni,sat}"
GPU="${GPU:-0}"
OUT=models/muril-langholdout
LOG=logs/langholdout_train.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

free=$(df --output=avail -BG / | tail -1 | tr -dc '0-9')
echo "[$(date '+%H:%M')] disk ${free}G free"
[[ "$free" -lt 8 ]] && { echo "under 8G free -- stopping"; exit 1; }

: > "$LOG"
echo "[$(date '+%H:%M')] training MuRIL without languages: $HOLD"
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/train_encoder.py \
  --base-model google/muril-base-cased --output-dir "$OUT" \
  --epochs 3 --batch-size 8 --max-len 512 --head-norm --no-checkpoints \
  --eval-limit 300 --exclude-languages "$HOLD" >> "$LOG" 2>&1
RC=$?
echo "[$(date '+%H:%M')] training rc=$RC"
grep -q "tensors match the checkpoint (100%)" "$LOG" || echo "WARNING: weight check not 100%"
[[ "$RC" -ne 0 ]] && { tail -20 "$LOG"; exit 1; }

# Score each held-out language on its own, plus the languages it did train on as control.
echo "[$(date '+%H:%M')] scoring held-out languages"
for L in ${HOLD//,/ }; do
  CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/analyze.py --limit 0 \
    --out-dir "results_langholdout/$L" --primary encoder-muril --bootstrap 1000 \
    --muril "$OUT/final" --only-langs "$L" --tools encoder-muril \
    > "logs/langholdout_${L}.log" 2>&1
  v=$(grep -E "^encoder-muril" "logs/langholdout_${L}.log" | tail -1)
  echo "  UNSEEN  $L : $v"
done

SEEN="bn,hi,mr,ne,kok,doi,sa,gu,kn,ml,or,pa,te,ur,en,brx,ks,sd"
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/analyze.py --limit 0 \
  --out-dir "results_langholdout/seen" --primary encoder-muril --bootstrap 1000 \
  --muril "$OUT/final" --only-langs "$SEEN" --tools encoder-muril \
  > logs/langholdout_seen.log 2>&1
echo "  SEEN (control) : $(grep -E '^encoder-muril' logs/langholdout_seen.log | tail -1)"

echo
echo "compare: MuRIL trained on all 23 languages scores 0.45% leakage overall"
