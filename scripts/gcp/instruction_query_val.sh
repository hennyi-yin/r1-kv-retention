#!/usr/bin/env bash
# Run the exploratory instruction-as-query validation (24 Task P cases, 744 episodes) on one GCP L4 VM.
# Run from the root of a checkout of this branch on a machine with an authenticated gcloud CLI:
#
#   PROJECT=my-gcp-project ZONE=us-central1-a bash scripts/gcp/instruction_query_val.sh
#
# It creates an on-demand g2-standard-8 VM (1x L4), copies `git archive HEAD`, installs the pinned stack,
# downloads Qwen3-1.7B from Hugging Face on the VM, runs the job, copies results to
# results/instruction_query_val/ and deletes the VM (set KEEP_VM=1 to keep it). Expect ~30-45 min, < USD 2.
set -euo pipefail

PROJECT=${PROJECT:?set PROJECT to your GCP project id}
ZONE=${ZONE:-us-central1-a}
VM=${VM:-r1-iq-val-$(date +%m%d%H%M)}
MACHINE=${MACHINE:-g2-standard-8}
OUT=${OUT:-results/instruction_query_val}
G="gcloud --project=$PROJECT"

IMAGE_FAMILY=$($G compute images list --project=deeplearning-platform-release --no-standard-images \
  --filter="family~^common-cu12[0-9]*-ubuntu-2204 AND NOT family~arm" --sort-by=~creationTimestamp \
  --limit=1 --format='value(family)')
echo "Image family: $IMAGE_FAMILY"

cleanup() {
  if [[ "${KEEP_VM:-0}" != 1 ]]; then
    echo "Deleting $VM"; $G compute instances delete "$VM" --zone="$ZONE" --quiet || true
  else
    echo "Keeping $VM (delete it yourself: gcloud compute instances delete $VM --zone=$ZONE)"
  fi
}
trap cleanup EXIT

$G compute instances create "$VM" --zone="$ZONE" --machine-type="$MACHINE" \
  --accelerator=type=nvidia-l4,count=1 --maintenance-policy=TERMINATE \
  --image-project=deeplearning-platform-release --image-family="$IMAGE_FAMILY" \
  --boot-disk-size=100GB --metadata=install-nvidia-driver=True

echo "Waiting for SSH..."
for i in $(seq 1 30); do
  $G compute ssh "$VM" --zone="$ZONE" --command='true' --quiet 2>/dev/null && break
  sleep 10
done

git archive --format=tar.gz -o /tmp/r1-src.tgz HEAD
$G compute scp /tmp/r1-src.tgz "$VM":~/r1-src.tgz --zone="$ZONE"

$G compute ssh "$VM" --zone="$ZONE" --command='bash -s' <<'REMOTE'
set -euo pipefail
for i in $(seq 1 30); do nvidia-smi >/dev/null 2>&1 && break; echo "waiting for driver"; sleep 20; done
nvidia-smi --query-gpu=name,driver_version --format=csv
mkdir -p ~/r1 && tar -xzf ~/r1-src.tgz -C ~/r1 && cd ~/r1
python3 -m venv ~/venv && . ~/venv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -q -r requirements.txt huggingface_hub pytest numpy
python - <<'PY'
from huggingface_hub import snapshot_download
import sys; sys.path.insert(0, "scripts")
from t3.common import MODEL_ID, MODEL_REVISION
print(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir="/home/" + __import__("getpass").getuser() + "/qwen3"))
PY
export R1_MODEL_DIR=~/qwen3
python -m pytest -q tests/test_t3_instruction_query.py tests/test_t3_baselines.py
mkdir -p results && python scripts/t3_instruction_query_val.py --output results/instruction_query_val 2>&1 | tee results/instruction_query_val.log
cp results/instruction_query_val.log results/instruction_query_val/run.log
REMOTE

mkdir -p "$OUT"
$G compute scp --recurse "$VM":~/r1/results/instruction_query_val/* "$OUT"/ --zone="$ZONE"
echo "Results in $OUT"; cat "$OUT/run.log" | tail -12
