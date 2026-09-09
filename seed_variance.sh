#!/usr/bin/env bash
# Training-run variance on the headline claim.
#
#   nohup setsid ./seed_variance.sh > logs/seeds.out 2>&1 &
#
# Every result so far comes from a single training run at seed 42, and the bootstrap
# CIs resample the EVAL SET, not training runs. So "MuRIL transfers better than
# IndicBERTv2" is currently separation under evaluation sampling only. This retrains
# both at two more seeds and reports the spread of real-text transfer -- the metric the
# paper's argument rests on.
#
# ~2.5h total. Trains with --no-checkpoints (disk) and scores transfer for each run.

set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs results_seeds

LOCK=logs/seeds.lock; exec 9>"$LOCK"
flock -n 9 || { echo "seed sweep already running"; exit 1; }

GPU="${GPU:-0}"
SEEDS="${SEEDS:-1 2}"          # 42 already exists as the original run
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

declare -A REPO=( [muril]="google/muril-base-cased" [indicbert2]="ai4bharat/IndicBERTv2-MLM-only" )

for arm in muril indicbert2; do
  for s in $SEEDS; do
    free=$(df --output=avail -BG / | tail -1 | tr -dc '0-9')
    [[ "$free" -lt 8 ]] && { echo "under 8G free -- stopping"; exit 1; }
    OUT="models/seed-${arm}-${s}"
    echo "[$(date '+%H:%M')] $arm seed=$s  (disk ${free}G)"

    if [ ! -s "$OUT/final/model.pt" ]; then
      CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/train_encoder.py \
        --base-model "${REPO[$arm]}" --output-dir "$OUT" \
        --epochs 3 --batch-size 8 --max-len 512 --head-norm --no-checkpoints \
        --seed "$s" --eval-limit 300 > "logs/seed_${arm}_${s}.log" 2>&1
      rc=$?
      echo "  train rc=$rc"
      [[ "$rc" -ne 0 ]] && { tail -12 "logs/seed_${arm}_${s}.log"; continue; }
      grep -q "tensors match the checkpoint (100%)" "logs/seed_${arm}_${s}.log" \
        || echo "  WARNING: weight verification not 100%"
    else
      echo "  reusing $OUT"
    fi

    # transfer is the metric under test; synthetic is known to be flat across these arms
    CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/eval_naamapadam.py \
      --langs hi,ta,or,as,bn,ml,mr,pa,te,kn,gu --limit 400 \
      --tools encoder-muril --muril "$OUT/final" \
      --out "results_seeds/naamapadam_${arm}_${s}.json" \
      > "logs/seed_${arm}_${s}_transfer.log" 2>&1
    echo "  transfer rc=$?"
  done
done

echo
./run.sh scripts/seed_report.py
