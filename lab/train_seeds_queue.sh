#!/usr/bin/env bash
# Runs the 5 fair-comparison ALM models (LM/CBM/CRM/Steerling/ICRM) under 2 additional seeds
# (seed=1337, the one every existing checkpoint already uses, counts as the 1st) so
# plot_metrics.py can report mean +/- error bar across 3 seeds instead of a single point
# estimate. Each run goes through train_resilient.sh's own crash-retry loop. Safe to re-run
# from scratch: any (model, seed) that already produced a completed checkpoint resumes and
# finishes near-instantly instead of retraining.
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

for seed in 1338 1339; do
  run lm_seed${seed}        model/bottleneck=none            wandb.group=test_proto seed=${seed}
  run cbm_seed${seed}       model/bottleneck=cb_with_loss    wandb.group=test_proto seed=${seed}
  run crm_seed${seed}       model/bottleneck=naive_residual  wandb.group=test_proto seed=${seed}
  run steerling_seed${seed} model/bottleneck=steerling       wandb.group=test_proto seed=${seed}
  run icrm_seed${seed}      model/bottleneck=residual        wandb.group=test_proto seed=${seed}
done

echo "##### QUEUE: ALL DONE #####"
