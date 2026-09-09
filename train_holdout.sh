#!/usr/bin/env bash
# Generalisation probe: hold three document types out of training, then score the
# model on exactly those types.
#
#   nohup setsid ./train_holdout.sh > logs/holdout.out 2>&1 &
#
# Same generator, same languages, same entity schema -- only the document register is
# unseen. If leakage on held-out types stays near the in-distribution number, the model
# learned Indic clinical PII. If it collapses, it learned these 14 templates.
#
# The three held out span deliberately different registers:
#   asha_worker_note  community health worker, informal field note
#   surgical_note     technical clinical prose
#   insurance_claim   administrative / financial

set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs results_holdout

LOCK=logs/holdout.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "A holdout run is already in progress. Watch: tail -f logs/holdout_train.log"
  exit 1
fi

HOLD="${HOLD:-asha_worker_note,surgical_note,insurance_claim}"
GPU="${GPU:-0}"
LOG=logs/holdout_train.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
if [[ "$free" -lt 8000 ]]; then
  echo "Only ${free} MiB free on GPU $GPU:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; exit 1
fi

: > "$LOG"
echo "[$(date +%H:%M:%S)] training MuRIL without: $HOLD"
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/train_encoder.py \
  --base-model google/muril-base-cased --output-dir models/encoder-muril-holdout \
  --epochs 3 --batch-size 8 --max-len 512 --head-norm --eval-limit 500 \
  --exclude-doc-types "$HOLD" >> "$LOG" 2>&1
RC=$?
echo "[$(date +%H:%M:%S)] training rc=$RC"
[[ "$RC" -ne 0 ]] && { tail -20 "$LOG"; exit 1; }

# Two scores from the same checkpoint: the unseen registers, and the seen ones.
# The gap between them is the generalisation result.
echo "[$(date +%H:%M:%S)] scoring HELD-OUT doc types"
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/analyze.py --limit 0 \
  --out-dir results_holdout/unseen --primary encoder-muril-holdout --bootstrap 2000 \
  --muril models/encoder-muril-holdout/final \
  --only-doc-types "$HOLD" \
  --tools regex,gliner-finetuned,encoder-muril \
  >> logs/holdout_unseen.log 2>&1
echo "  rc=$?"

echo "[$(date +%H:%M:%S)] scoring SEEN doc types"
SEEN=$(python3 - <<'PY'
import json
from collections import Counter
hold=set("asha_worker_note,surgical_note,insurance_claim".split(","))
c=Counter()
for line in open('indicphi/eval.jsonl'):
    c[json.loads(line).get('doc_type_id')]+=1
print(",".join(sorted(set(c)-hold)))
PY
)
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/analyze.py --limit 0 \
  --out-dir results_holdout/seen --primary encoder-muril-holdout --bootstrap 2000 \
  --muril models/encoder-muril-holdout/final \
  --only-doc-types "$SEEN" \
  --tools regex,gliner-finetuned,encoder-muril \
  >> logs/holdout_seen.log 2>&1
echo "  rc=$?"

echo
echo "=============== GENERALISATION ==============="
echo "--- UNSEEN document types ($HOLD) ---"
sed -n '/LEAKAGE with/,/^$/p' logs/holdout_unseen.log | grep -E "encoder-muril|gliner|regex"
echo "--- SEEN document types ---"
sed -n '/LEAKAGE with/,/^$/p' logs/holdout_seen.log | grep -E "encoder-muril|gliner|regex"
