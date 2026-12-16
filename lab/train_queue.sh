#!/usr/bin/env bash
# Runs the remaining fair-comparison retrains in sequence, each through train_resilient.sh's
# own crash-retry loop. Safe to re-run from scratch: any model whose run already produced a
# completed checkpoint will resume and finish near-instantly instead of retraining.
set -u
cd "$(dirname "$0")"
export MAX_ATTEMPTS="${MAX_ATTEMPTS:-15}"

run() {
  name="$1"; shift
  echo "##### QUEUE: starting $name #####"
  if ./train_resilient.sh "$name" "$@"; then
    echo "##### QUEUE: $name SUCCEEDED #####"
  else
    echo "##### QUEUE: $name FAILED -- gave up after $MAX_ATTEMPTS attempts #####"
  fi
}

run cbm_dlm      model/bottleneck=cb_with_loss  model/backbone=dlm wandb.group=test_proto
run naive_alm    model/bottleneck=naive_residual                   wandb.group=test_proto
run naive_dlm    model/bottleneck=naive_residual model/backbone=dlm wandb.group=test_proto
run residual_dlm model/bottleneck=residual       model/backbone=dlm wandb.group=test_proto
run steerling_alm   model/bottleneck=steerling                      wandb.group=test_proto
run steerling_dlm   model/bottleneck=steerling   model/backbone=dlm wandb.group=test_proto

echo "##### QUEUE: ALL DONE #####"
