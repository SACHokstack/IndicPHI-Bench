#!/usr/bin/env bash
# Full unattended run: fine-tune GLiNER, verify the run was clean, then score every
# tool on the same held-out documents.
#
#   ./run_full.sh            # single GPU (default, safe)
#   MODE=ddp ./run_full.sh   # both GPUs
#
# Detached so it survives closing the terminal:
#   nohup setsid ./run_full.sh > /dev/null 2>&1 &
# Progress:
#   tail -f logs/train.log

set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs results

MODE="${MODE:-single}"
EPOCHS="${EPOCHS:-3}"
BATCH="${BATCH:-4}"          # 4 measured faster AND lighter than 8 here
FALLBACK_BATCH="${FALLBACK_BATCH:-4}"
GPU="${GPU:-0}"
EVAL_DOCS="${EVAL_DOCS:-2000}"   # 0 = every held-out doc
TRAIN_DOCS="${TRAIN_DOCS:-0}"    # 0 = all; small value smoke-tests this script
BASE=models/base/gliner_multi_pii-v1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True


# --------------------------------------------------------------- single-run lock
# setsid detaches, so a shell reports the job "Done" instantly and it is easy to
# launch this several times by accident. Concurrent runs collide on the DDP port and
# scribble over each other's logs, so take an exclusive lock and exit if one is held.
LOCK=logs/run.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "A run is already in progress (lock: $LOCK)."
  echo "Watch it with:  tail -f logs/train.log"
  echo "Stop it with :  pkill -f run_full.sh"
  exit 1
fi
echo $$ >&9

# Pick a free rendezvous port rather than a fixed one.
find_free_port() {
  python3 - <<'PY2'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY2
}
MASTER_PORT="${MASTER_PORT:-$(find_free_port)}"

STAMP=$(date +%Y%m%d_%H%M%S)
TRAIN_LOG=logs/train.log
: > "$TRAIN_LOG"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$TRAIN_LOG"; }

say "mode=$MODE epochs=$EPOCHS batch=$BATCH gpu=$GPU eval_docs=$EVAL_DOCS port=$MASTER_PORT"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | tee -a "$TRAIN_LOG"


# ------------------------------------------------------------- watchdog
# A DDP rank desync (one rank skipping a batch the other did not) hangs silently
# rather than crashing -- an unattended run would sit there all night making no
# progress. Kill the run if the log stops growing for STALL_MIN minutes.
STALL_MIN="${STALL_MIN:-25}"
watchdog() {
  local pid=$1 last=0 idle=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep 60
    local now
    now=$(stat -c%s "$TRAIN_LOG" 2>/dev/null || echo 0)
    if [[ "$now" -eq "$last" ]]; then
      idle=$((idle+1))
      if [[ "$idle" -ge "$STALL_MIN" ]]; then
        say "WATCHDOG: no log output for ${STALL_MIN}m -- run appears hung, killing"
        pkill -TERM -P "$pid" 2>/dev/null
        kill -TERM "$pid" 2>/dev/null
        sleep 10
        kill -KILL "$pid" 2>/dev/null
        return
      fi
    else
      idle=0
    fi
    last=$now
  done
}

# ---------------------------------------------------------------- train
START=$SECONDS
train_once() {
  local mode=$1 batch=$2
  say "starting training: mode=$mode batch=$batch"
  if [[ "$mode" == "ddp" ]]; then
    ./run.sh -m torch.distributed.run --nproc_per_node=2 --master_port="$MASTER_PORT" \
      scripts/train_gliner.py --base-model "$BASE" \
      --epochs "$EPOCHS" --batch-size "$batch" --grad-checkpointing \
      --limit "$TRAIN_DOCS" --ddp-find-unused false >> "$TRAIN_LOG" 2>&1 &
  else
    CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/train_gliner.py --base-model "$BASE" \
      --epochs "$EPOCHS" --batch-size "$batch" --grad-checkpointing \
      --limit "$TRAIN_DOCS" >> "$TRAIN_LOG" 2>&1 &
  fi
  local pid=$!
  watchdog "$pid" & local wd=$!
  wait "$pid"; local rc=$?
  kill "$wd" 2>/dev/null
  return $rc
}

train_once "$MODE" "$BATCH"
TRAIN_RC=$?

# A CUDA OOM on one DDP rank makes that rank skip its backward pass while the other
# does not, so gradient reduction desyncs and the job dies. Single-GPU has no such
# failure mode, so fall back rather than leaving an unattended run with nothing.
if [[ "$TRAIN_RC" -ne 0 && "$MODE" == "ddp" ]]; then
  say "DDP run failed (rc=$TRAIN_RC) -- falling back to single GPU at batch $FALLBACK_BATCH"
  say "note: DDP cannot survive GLiNER's OOM batch-skipping; this is expected"
  MODE=single
  train_once single "$FALLBACK_BATCH"
  TRAIN_RC=$?
fi
ELAPSED=$(( SECONDS - START ))
say "training exited rc=$TRAIN_RC after $((ELAPSED/60)) min"

# ------------------------------------------------- verify the run was clean
# GLiNER swallows CUDA OOM and skips the batch, so a run can "succeed" having
# trained on almost nothing. Any skip invalidates the numbers -- surface it loudly.
SKIPS=$(grep -c 'Skipping batch due to CUDA OOM' "$TRAIN_LOG")
say "OOM skipped batches: $SKIPS"
if [[ "$SKIPS" -gt 0 ]]; then
  say "WARNING: $SKIPS batches were dropped -- model is undertrained and biased"
  say "         toward short documents. Re-run with --batch-size $((BATCH/2))."
fi

if [[ "$TRAIN_RC" -ne 0 ]]; then
  say "TRAINING FAILED -- last 30 lines:"
  tail -30 "$TRAIN_LOG"
  say "skipping evaluation"
  exit 1
fi

MODEL=models/gliner-indicphi/final
if [[ ! -d "$MODEL" ]]; then
  say "no checkpoint at $MODEL -- skipping evaluation"
  exit 1
fi
say "checkpoint saved: $MODEL"

# ---------------------------------------------------------------- evaluate
say "evaluating all tools on the held-out split"
CUDA_VISIBLE_DEVICES=$GPU ./run.sh scripts/evaluate.py \
  --tools regex,presidio,gliner-zeroshot,gliner-finetuned \
  --finetuned "$MODEL" \
  --zeroshot "$BASE" \
  --limit "$EVAL_DOCS" \
  --spacy-model models/spacy/en_core_web_lg/en_core_web_lg-3.8.0 \
  >> logs/eval.log 2>&1
EVAL_RC=$?
say "evaluation exited rc=$EVAL_RC"

cp -f results/comparison.json "results/comparison_${STAMP}.json" 2>/dev/null

echo
echo "================= RESULTS ================="
tail -25 logs/eval.log
echo "==========================================="
say "DONE. train=logs/train.log eval=logs/eval.log results=results/comparison.json"
