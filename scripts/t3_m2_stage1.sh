#!/usr/bin/env bash
# Stage 1 of the T3 M2 plan: full-cache and closed-book reference runs for prompt selection.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
D=artifacts/t3_m2/data/validation
for pv in syn-v1-qwen3-nonthinking-codecue syn-v1-qwen3-nonthinking-plain qa-v1-qwen3-nonthinking-answercue qa-v1-qwen3-nonthinking-plain; do
  $PY scripts/t3_run.py evaluate --inputs $D/$pv/inputs.jsonl.gz --output results/t3_m2/reference --run-id m2-ref --methods full_cache
done
for pv in qa-closedbook-v1-qwen3-nonthinking-answercue qa-closedbook-v1-qwen3-nonthinking-plain; do
  $PY scripts/t3_run.py evaluate --inputs $D/$pv/inputs.jsonl.gz --output results/t3_m2/reference --run-id m2-ref --methods closed_book
done
