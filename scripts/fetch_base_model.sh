#!/usr/bin/env bash
# Resumable fetch of the GLiNER base checkpoint.
#
# This host's connection stalls mid-transfer: the socket stays open but throughput
# drops to zero, so hf/uv sit there forever and eventually time out having made no
# progress. curl's --speed-limit/--speed-time kills a transfer that drops under
# 10 KB/s for 60s, and `-C -` resumes from whatever landed, so the retry loop makes
# forward progress across stalls instead of restarting.

set -uo pipefail

REPO="urchade/gliner_multi_pii-v1"
DEST="$(dirname "$0")/../models/base/gliner_multi_pii-v1"
EXPECTED=1155900362

mkdir -p "$DEST"
cd "$DEST"

curl -sSL -o gliner_config.json \
  "https://huggingface.co/${REPO}/resolve/main/gliner_config.json" || true

URL="https://huggingface.co/${REPO}/resolve/main/pytorch_model.bin"
attempt=0
while true; do
  have=$(stat -c%s pytorch_model.bin 2>/dev/null || echo 0)
  if [[ "$have" -ge "$EXPECTED" ]]; then
    echo "COMPLETE: $((have/1048576)) MB"
    break
  fi
  attempt=$((attempt+1))
  if [[ "$attempt" -gt 400 ]]; then
    echo "GAVE_UP after $attempt attempts at $((have/1048576))/$((EXPECTED/1048576)) MB"
    exit 1
  fi
  echo "attempt $attempt: $((have/1048576))/$((EXPECTED/1048576)) MB"
  curl -sL -C - -o pytorch_model.bin \
       --speed-limit 10000 --speed-time 60 \
       --connect-timeout 30 "$URL" || true
  sleep 3
done

echo "BASE_MODEL_READY $DEST"
