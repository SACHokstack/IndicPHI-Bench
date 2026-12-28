#!/usr/bin/env bash
# NandiBERT vs MuRIL: every training and scoring job, one worker per GPU.
#
#   nohup setsid ./nandi_queue.sh 0 > logs/nandi/queue_gpu0.out 2>&1 < /dev/null &
#   nohup setsid ./nandi_queue.sh 1 > logs/nandi/queue_gpu1.out 2>&1 < /dev/null &
#
# Safe to run again at any time, e.g. after a reboot: finished steps are skipped, a step
# that was cut off starts over, and two workers never take the same job (flock, released
# by the kernel if a worker dies). A failed step is written to results_nandi/FAILED.txt
# and the worker moves on; failed jobs are retried later, up to 3 failures each.
#
# Each worker starts with its own model size and then helps with what is left.

set -uo pipefail
cd "$(dirname "$0")"
GPU="${1:?usage: ./nandi_queue.sh <gpu 0|1>}"
R=results_nandi; L=logs/nandi
mkdir -p "$R/status" "$R/real" "$R/preds_real" "$R/synth" "$R/ceiling" "$L/locks"

exec 8>"$L/locks/worker_gpu$GPU.lock"
flock -n 8 || { echo "a worker for GPU $GPU is already running"; exit 1; }

export CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_MODULES_CACHE="$PWD/$L/hf_modules_gpu$GPU"   # the workers must not share this

LANGS=hi,ta,or,as,bn,ml,mr,pa,te,kn,gu
SMALL="150m-A-42 150m-B-42 150m-A-1 150m-B-1 150m-A-2 150m-B-2 150m-C-42"
BIG="450m-A-42 450m-B-42 450m-A-1 450m-B-1 450m-A-2 450m-B-2 450m-C-42"
rev() { tr ' ' '\n' <<< "$1" | tac | tr '\n' ' '; }
if [[ "$GPU" == 0 ]]; then
  JOBS="muril-A-42 muril-A-1 muril-A-2 $SMALL $(rev "$BIG")"
else
  JOBS="$BIG $(rev "$SMALL") muril-A-2 muril-A-1 muril-A-42"
fi

say() { echo "[$(date '+%m-%d %H:%M:%S')] gpu$GPU $*"; }

step() {  # step <job> <step> <command...>: run once, log it, remember success
  local job=$1 name=$2 t0=$SECONDS rc; shift 2
  local ok="$R/status/$job.$name.ok" log="$L/$job.$name.log"
  [[ -e "$ok" ]] && return 0
  [[ -s "$log" ]] && mv "$log" "$log.$(date +%s).old"
  say "$job $name: start"
  "$@" > "$log" 2>&1; rc=$?
  if [[ $rc -eq 0 ]]; then
    echo "$(date '+%F %T') seconds=$((SECONDS - t0)) gpu=$GPU" > "$ok"
    say "$job $name: ok in $((SECONDS - t0))s"
  else
    echo "$(date '+%F %T') $job $name rc=$rc gpu=$GPU log=$log" >> "$R/FAILED.txt"
    say "$job $name: FAILED rc=$rc, see $log"
  fi
  return $rc
}

train() {  # train <job> <command...>: on out-of-memory, retry with checkpointing
  local job=$1; shift
  step "$job" train "$@" && return 0
  grep -qi "out of memory" "$L/$job.train.log" || return 1
  [[ " $* " == *" --grad-checkpointing "* ]] && return 1
  say "$job: out of memory, retrying with --grad-checkpointing"
  echo "$(date '+%F %T') $job used --grad-checkpointing after running out of memory" >> "$R/CHANGES.txt"
  step "$job" train "$@" --grad-checkpointing
}

weights_ok() {  # every weight-check line must say N/N
  python3 - "$1" <<'E'
import re, sys
hits = re.findall(r"weight check: (\d+)/(\d+)", open(sys.argv[1], errors="ignore").read())
sys.exit(0 if hits and all(a == b for a, b in hits) else 1)
E
}

run_job() {
  local job=$1 size setup seed base flags out ckpt=()
  IFS=- read -r size setup seed <<< "$job"
  out="models/nandi-exp-$job"
  case $size in
    muril) base=google/muril-base-cased ;;
    150m)  base=models/NandiBERT-150M ;;
    # Batch 8 does not fit in 12 GB without it (tested). Same batch, same maths, slower.
    450m)  base=models/NandiBERT-450M; ckpt=(--grad-checkpointing) ;;
  esac
  [[ -e "$R/status/$job.done" ]] && return 0
  if [[ $(grep -c " $job " "$R/FAILED.txt" 2>/dev/null) -ge 3 ]]; then
    say "$job already failed 3 times, leaving it (clear its lines in $R/FAILED.txt to retry)"
    return 1
  fi

  local free; free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
  if [[ "$free" -lt 8 ]]; then
    echo "$(date '+%F %T') $job skipped: only ${free}G disk free" >> "$R/FAILED.txt"
    say "$job skipped, only ${free}G disk free"; return 1
  fi
  local mem need=6500; [[ $size == 450m ]] && need=9500
  for _ in $(seq 30); do   # someone else may be using the card for a moment
    mem=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
    [[ "$mem" -ge "$need" ]] && break
    say "$job waiting: ${mem} MiB free, want $need"; sleep 60
  done

  if [[ $setup == C ]]; then
    train "$job" ./run.sh scripts/train_ceiling.py --base-model "$base" \
      --output-dir "$out" --per-lang 10000 --epochs 2 --mlm-head "${ckpt[@]}" || return 1
    weights_ok "$L/$job.train.log" || { echo "$(date '+%F %T') $job weight check not 100%" >> "$R/FAILED.txt"; return 1; }
    step "$job" score ./run.sh scripts/score_ceiling.py --model "$out/final" \
      --out "$R/ceiling/$job.json" || return 1
  else
    flags=--head-norm; [[ $setup == B ]] && flags=--mlm-head
    train "$job" ./run.sh scripts/train_encoder.py --base-model "$base" \
      --output-dir "$out" --epochs 3 --batch-size 8 --max-len 512 $flags \
      --no-checkpoints --seed "$seed" "${ckpt[@]}" || return 1
    # MuRIL's file format cannot be checked by the script; it was checked separately.
    [[ $size == muril ]] || weights_ok "$L/$job.train.log" || { echo "$(date '+%F %T') $job weight check not 100%" >> "$R/FAILED.txt"; return 1; }
    step "$job" real ./run.sh scripts/eval_naamapadam.py --langs $LANGS --limit 400 \
      --tools encoder-muril --muril "$out/final" --out "$R/real/$job.json" \
      --save-preds "$R/preds_real/$job.json" || return 1
    if [[ $seed == 42 ]]; then
      step "$job" synth ./run.sh scripts/analyze.py --limit 0 --tools encoder-muril \
        --muril "$out/final" --out-dir "$R/synth/$job" || return 1
    fi
  fi
  date '+%F %T' > "$R/status/$job.done"
  ./run.sh scripts/nandi_report.py > "$L/report_gpu$GPU.log" 2>&1
}

say "worker started (pid $$)"
for pass in 1 2; do
  [[ $pass == 2 ]] && say "second pass over anything unfinished"
  for job in $JOBS; do
    exec 7>"$L/locks/$job.lock"
    flock -n 7 || continue            # the other worker has it
    run_job "$job"
    flock -u 7
  done
done
./run.sh scripts/nandi_report.py > "$L/report_gpu$GPU.log" 2>&1
n=0; for job in muril-A-42 muril-A-1 muril-A-2 $SMALL $BIG; do [[ -e "$R/status/$job.done" ]] && n=$((n + 1)); done
say "worker finished: $n of 17 jobs done"
[[ $n -eq 17 ]] && date '+%F %T' > "$R/ALL_DONE"
exit 0
