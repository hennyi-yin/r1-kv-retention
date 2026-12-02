#!/usr/bin/env bash
# Stage 2-3 of the T3 M2 plan: validation matrix, scoring, audit, replay and RL interop.
# Usage: bash scripts/t3_m2_stage2.sh <synthetic prompt_version> <qa prompt_version>
set -euo pipefail
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
D=artifacts/t3_m2/data/validation
OUT=results/t3_m2/matrix
SYN=$1; QA=$2
for pv in "$SYN" "$QA"; do
  $PY scripts/t3_run.py evaluate --inputs $D/$pv/inputs.jsonl.gz --output $OUT --run-id m2-matrix \
      --methods sink_recent k_norm k_norm_min_diag random --log-every 20
done
$PY scripts/t3_run.py score --results $OUT/results.jsonl --labels $D/$SYN/labels.jsonl.gz $D/$QA/labels.jsonl.gz --output $OUT/scored.jsonl.gz
$PY scripts/t3_run.py replay --inputs $D/$SYN/inputs.jsonl.gz --results $OUT/results.jsonl --output results/t3_m2/replay_syn.json
$PY scripts/t3_run.py replay --inputs $D/$QA/inputs.jsonl.gz --results $OUT/results.jsonl --output results/t3_m2/replay_qa.json
$PY scripts/t3_interop.py --t2-src results/t2_interop/src --t2-commit "$(git rev-parse origin/codex/t2-training)" \
    --checkpoints results/t2_interop/ckpt/shock_seed7917.pt results/t2_interop/ckpt/fixed_seed7917.pt \
    --inputs $D/$SYN/inputs.jsonl.gz $D/$QA/inputs.jsonl.gz --cases 4 --output results/t3_m2/interop_t2_bridge.json
