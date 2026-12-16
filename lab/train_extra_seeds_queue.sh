#!/usr/bin/env bash
# Trains LM+SAE and ICRM (concept_steering_v6) for seeds 1338/1339 -- the 2 additional seeds
# matching train_seeds_queue.sh's convention (seed=1337 already exists for both, counts as the
# 1st). Waits for the currently running train_seeds_queue.sh's steerling_seed1339 step to finish
# first (so the two queues don't compete for the machine at once), then stops that queue before
# it starts icrm_seed1339 (model/bottleneck=residual, the now-dropped ICRM_old) -- that bar was
# removed from the plots in favor of this script's concept_steering_v6 run, so training its
# 1339 seed would be wasted compute. Safe to re-run from scratch: any (model, seed) that already
# produced a completed checkpoint resumes and finishes near-instantly instead of retraining.
set -u
cd "$(dirname "$0")"
export MAX_ATTEMPTS="${MAX_ATTEMPTS:-15}"

echo "##### QUEUE: waiting for steerling_seed1339 to finish #####"
while ! grep -qE "QUEUE: steerling_seed1339 (SUCCEEDED|FAILED)" /tmp/train_seeds_queue_main.log 2>/dev/null; do
  sleep 30
done
echo "##### QUEUE: steerling_seed1339 finished -- stopping now-unneeded legacy icrm_seed1339 (ICRM_old) #####"
kill 50755 2>/dev/null
pkill -f "train_resilient.sh icrm_seed1339" 2>/dev/null
pkill -f "run_auto.py model/bottleneck=residual .*seed=1339" 2>/dev/null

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
  run sae_seed${seed}   model/bottleneck=sae                 wandb.group=test_proto seed=${seed}
  # steering.every_n_steps=1 is required: concept_steering_v6.yaml's own header comment says it
  # must be trained this way (inject losses every step), and it's part of the config hash --
  # omitting it hashes to a different, nonexistent checkpoint and silently retrains from scratch.
  run csm_v6_seed${seed} model/bottleneck=concept_steering_v6 wandb.group=test_proto seed=${seed} steering.every_n_steps=1
done

echo "##### QUEUE: ALL DONE #####"
