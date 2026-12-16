#!/usr/bin/env bash
# Crash-resilient single-run launcher: retries run_auto.py through the known MPS SIGTRAP
# (pytorch/pytorch#178079) by promoting the last-v1.ckpt Lightning leaves behind on a crash to
# last.ckpt, then relaunching with training.resume_from_checkpoint=true so it continues from
# the exact same config hash instead of starting a fresh run.
#
# Usage: ./train_resilient.sh <log_name> <hydra overrides...>
# Example: ./train_resilient.sh cbm_dlm model/bottleneck=cb_with_loss model/backbone=dlm wandb.group=test_proto
set -u
LOG_NAME="$1"
shift
OVERRIDES="$@"
LOGFILE="/tmp/train_${LOG_NAME}.log"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-15}"
PYTHON="${PYTHON:-/Users/pie/.local/share/mamba/envs/babysteerling/bin/python}"
cd "$(dirname "$0")"

for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  echo "=== attempt $attempt: $OVERRIDES ===" | tee -a "$LOGFILE"
  "$PYTHON" run_auto.py $OVERRIDES training.resume_from_checkpoint=true 2>&1 | tee -a "$LOGFILE"
  # Exit code of the python process, not of `tee` (which always succeeds).
  EXIT_CODE="${PIPESTATUS[0]}"

  if [ "$EXIT_CODE" -eq 0 ]; then
    echo "=== SUCCESS: $LOG_NAME ===" | tee -a "$LOGFILE"
    exit 0
  fi

  echo "=== crashed (attempt $attempt, exit code $EXIT_CODE), looking for checkpoint to recover ===" | tee -a "$LOGFILE"
  HASH=$(tr '\r' '\n' < "$LOGFILE" | grep -oE "hash '[a-f0-9]+'" | tail -1 | grep -oE '[a-f0-9]+')
  if [ -z "$HASH" ]; then
    echo "=== no hash found yet, retrying fresh ===" | tee -a "$LOGFILE"
    continue
  fi
  CKPT_DIR="checkpoints/babysteerling-runs/$HASH"
  if [ -f "$CKPT_DIR/last-v1.ckpt" ]; then
    cp "$CKPT_DIR/last-v1.ckpt" "$CKPT_DIR/last.ckpt"
    echo "=== promoted last-v1.ckpt -> last.ckpt for $HASH ===" | tee -a "$LOGFILE"
  fi
done
echo "=== GAVE UP after $MAX_ATTEMPTS attempts: $LOG_NAME ===" | tee -a "$LOGFILE"
exit 1
