#!/usr/bin/env bash
# Score an already-trained arm (synthetic benchmark + real-text transfer).
#   ./score_arm.sh <name>
# Each arm gets its own prediction cache: arms are scored under the tool name
# "encoder-muril" (they are passed via --muril), so a shared cache dir would hand
# one arm another's predictions.
set -uo pipefail
cd "$(dirname "$0")"
NAME="${1:?usage: ./score_arm.sh <name>}"
GPU="${GPU:-0}"
OUT="models/encoder-${NAME}/final"
[ -s "$OUT/model.pt" ] || { echo "no trained model at $OUT"; exit 1; }
mkdir -p "results_arm/$NAME"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ML=512
grep -q '"max_len": 1024' "$OUT/meta.json" 2>/dev/null && ML=1024

echo "[$(date '+%H:%M')] $NAME: synthetic benchmark (max_len $ML)"
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/analyze.py --limit 0 \
  --out-dir "results_arm/$NAME" --primary encoder-muril --bootstrap 2000 \
  --muril "$OUT" --tools regex,gliner-finetuned,encoder-muril \
  > "logs/score_${NAME}_synth.log" 2>&1
echo "  rc=$?"

echo "[$(date '+%H:%M')] $NAME: real-text transfer"
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/eval_naamapadam.py \
  --langs hi,ta,or,as,bn,ml,mr,pa,te,kn,gu --limit 400 \
  --tools encoder-muril --muril "$OUT" \
  --out "results_arm/$NAME/naamapadam.json" \
  > "logs/score_${NAME}_transfer.log" 2>&1
echo "  rc=$?"

echo "--- $NAME ---"
grep -E "^encoder-muril" "logs/score_${NAME}_synth.log" | tail -2
sed -n '/PER: group-labelled recall/,$p' "logs/score_${NAME}_transfer.log" | grep encoder-muril
