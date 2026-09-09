#!/usr/bin/env bash
# Live view of the current run. Refreshes in place; Ctrl-C to exit (the run keeps going).
#   ./status.sh          # refresh every 5s
#   ./status.sh 10       # every 10s
#   ./status.sh 0        # print once and exit

cd "$(dirname "$0")"
INTERVAL="${1:-5}"
TRAIN_LOG=logs/train.log
EVAL_LOG=logs/eval.log

render() {
  local now running phase last skips
  now=$(date +%H:%M:%S)
  if pgrep -f "scripts/train_gliner\.py" >/dev/null 2>&1; then
    running="yes"; phase="training"
  elif pgrep -f "scripts/evaluate\.py" >/dev/null 2>&1; then
    running="yes"; phase="evaluating"
  elif pgrep -f "run_full\.sh" >/dev/null 2>&1; then
    running="yes"; phase="starting/finishing"
  else
    running="no"; phase="not running"
  fi

  # tqdm writes progress with \r, so split on it and take the newest bar.
  last=$(tr '\r' '\n' < "$TRAIN_LOG" 2>/dev/null | grep -E "[0-9]+/[0-9]+ \[" | tail -1)
  skips=$(grep -c 'Skipping batch due to CUDA OOM' "$TRAIN_LOG" 2>/dev/null); skips=${skips:-0}

  printf '\033[H\033[2J'
  printf '  GLiNER indicphi -- %s\n' "$now"
  printf '  ---------------------------------------------------------\n'
  printf '  state    : %s (%s)\n' "$running" "$phase"

  if [[ -n "$last" ]]; then
    local pct step total elapsed eta rate
    pct=$(grep -oE '^ *[0-9]+%' <<<"$last" | tr -d ' %')
    step=$(grep -oE '[0-9]+/[0-9]+' <<<"$last" | head -1)
    elapsed=$(grep -oE '\[[0-9:]+<' <<<"$last" | tr -d '[<')
    eta=$(grep -oE '<[0-9:]+,' <<<"$last" | tr -d '<,')
    rate=$(grep -oE '[0-9.]+s/it|[0-9.]+it/s' <<<"$last" | tail -1)
    printf '  progress : %s%%  (step %s)\n' "${pct:-?}" "${step:-?}"
    printf '  elapsed  : %s     remaining: %s     speed: %s\n' "${elapsed:-?}" "${eta:-?}" "${rate:-?}"
    # bar
    local filled=$(( ${pct:-0} / 2 ))
    printf '  ['
    printf '%0.s#' $(seq 1 $filled) 2>/dev/null
    printf '%0.s.' $(seq 1 $((50 - filled))) 2>/dev/null
    printf ']\n'
  else
    printf '  progress : (no progress line yet)\n'
  fi

  if [[ "$skips" -gt 0 ]]; then
    printf '  OOM skips: %s  <-- batches dropped, results will be biased\n' "$skips"
  else
    printf '  OOM skips: 0  (clean)\n'
  fi

  local ep; ep=$(grep -c "'eval_loss'" "$TRAIN_LOG" 2>/dev/null); ep=${ep:-0}
  printf '  epochs   : %s of %s complete\n' "$ep" "${EPOCHS_TOTAL:-3}"
  local losses
  losses=$(grep -oE "'eval_loss': '[0-9.]+'" "$TRAIN_LOG" 2>/dev/null | grep -oE '[0-9.]+' | tr '\n' ' ')
  [[ -n "$losses" ]] && printf '  eval loss: %s\n' "$losses"

  printf '  gpu      : %s\n' "$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' | ')"
  printf '  ---------------------------------------------------------\n'
  tail -3 "$TRAIN_LOG" 2>/dev/null | tr '\r' '\n' | grep -E '^\[[0-9]' | sed 's/^/  /'
  if [[ "$running" == "no" ]] && [[ -f results/comparison.json ]]; then
    printf '\n  RESULTS:\n'
    tail -12 "$EVAL_LOG" 2>/dev/null | grep -E "^(tool|regex|presidio|gliner)" | sed 's/^/  /'
  fi
  printf '\n  Ctrl-C to close this view (the run keeps going)\n'
}

if [[ "$INTERVAL" == "0" ]]; then render; exit 0; fi
while true; do render; sleep "$INTERVAL"; done
