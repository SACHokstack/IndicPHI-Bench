#!/usr/bin/env bash
# Thin wrapper so every script runs on an interpreter that has torch+CUDA and gliner.
#
# This machine's network is ~9 MB/min, so building a fresh torch install here costs
# roughly six hours. PY points at an existing venv that already has the stack; only
# the interpreter is borrowed, no code or data from that project is used. Point PY
# somewhere else and nothing in scripts/ has to change.
#
#   ./run.sh scripts/evaluate.py --tools regex --limit 300
#   ./run.sh -m torch.distributed.run --nproc_per_node=2 scripts/train_gliner.py

set -euo pipefail
PY="${PY:-/home/sach/IndicRedact/.venv/bin/python}"

if [[ ! -x "$PY" ]]; then
  echo "interpreter not found: $PY" >&2
  echo "set PY=/path/to/python (needs torch+cuda, gliner, transformers, presidio)" >&2
  exit 1
fi

cd "$(dirname "$0")"
# scripts/ import each other as flat modules (labels, predictors).
export PYTHONPATH="$(pwd)/scripts:${PYTHONPATH:-}"
exec "$PY" "$@"
