#!/usr/bin/env bash
# Data-efficiency curve, measured on BOTH axes.
#
#   nohup setsid ./scaling_ablation.sh > logs/scaling.out 2>&1 &
#
# The usual version of this experiment plots in-distribution F1 against training size.
# That would be misleading here: six encoders tie on the synthetic benchmark while
# spanning 100x on real text, so in-distribution F1 is known not to track real-world
# behaviour. Each point is therefore scored twice -- synthetic leakage AND real-text
# transfer recall -- and the interesting result is whether the two curves diverge.
#
# MuRIL-base throughout (best transfer, 28 min at full data), --no-checkpoints because
# four extra 2.7GB checkpoints will not fit.

set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs results_scaling

LOCK=logs/scaling.lock; exec 9>"$LOCK"
flock -n 9 || { echo "scaling ablation already running"; exit 1; }

GPU="${GPU:-0}"
SIZES="${SIZES:-1000 2500 5000 10000}"   # 22554 = full, already trained as encoder-muril
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for N in $SIZES; do
  free=$(df --output=avail -BG / | tail -1 | tr -dc '0-9')
  echo "[$(date '+%H:%M')] disk ${free}G free; training on $N docs"
  [[ "$free" -lt 8 ]] && { echo "under 8G free -- stopping"; exit 1; }

  OUT=models/scale-${N}
  if [ ! -s "$OUT/final/model.pt" ]; then
    CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/train_encoder.py \
      --base-model google/muril-base-cased --output-dir "$OUT" \
      --epochs 3 --batch-size 8 --max-len 512 --head-norm --no-checkpoints \
      --limit "$N" --eval-limit 300 > "logs/scale_${N}.log" 2>&1
    rc=$?
    echo "  train rc=$rc"
    [[ "$rc" -ne 0 ]] && { tail -15 "logs/scale_${N}.log"; continue; }
  else
    echo "  reusing existing $OUT"
  fi

  echo "[$(date '+%H:%M')] scoring $N: synthetic"
  CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/analyze.py --limit 0 \
    --out-dir "results_scaling/$N" --primary encoder-muril --bootstrap 1000 \
    --muril "$OUT/final" --tools encoder-muril \
    > "logs/scale_${N}_synth.log" 2>&1
  echo "  rc=$?"

  echo "[$(date '+%H:%M')] scoring $N: real-text transfer"
  CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/eval_naamapadam.py \
    --langs hi,ta,or,as,bn,ml,mr,pa,te,kn,gu --limit 400 \
    --tools encoder-muril --muril "$OUT/final" \
    --out "results_scaling/naamapadam_${N}.json" \
    > "logs/scale_${N}_transfer.log" 2>&1
  echo "  rc=$?"
done

echo
echo "[$(date '+%H:%M')] curve:"
./run.sh scripts/scaling_report.py
