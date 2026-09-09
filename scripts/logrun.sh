#!/usr/bin/env bash
# Append a timestamped entry to LAB_NOTES.md.
#   ./scripts/logrun.sh "muril holdout" "leakage 0.31% unseen vs 0.22% seen"
# Keeps the running log honest when a result lands between sessions.
cd "$(dirname "$0")/.."
printf '\n- **%s** — %s: %s\n' "$(date '+%b %d %H:%M')" "${1:-note}" "${2:-}" >> LAB_NOTES.md
echo "logged to LAB_NOTES.md"
