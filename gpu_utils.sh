#!/usr/bin/env bash
# Shared helpers for the ICLR-extension run scripts on this shared, multi-user
# GPU machine: pick whichever GPU currently has the most free memory (load
# fluctuates as other users' jobs start/stop), and retry a training call a
# few times before giving up, since a transient OOM caused by another user's
# job is not a reason to abort a multi-hour unattended pipeline.

pick_gpu() {
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | sort -t',' -k2 -n -r | head -1 | cut -d',' -f1 | tr -d ' '
}

run_retry() {
  local max_attempts=3
  local attempt=1
  local delay=30
  until "$@"; do
    if [ $attempt -ge $max_attempts ]; then
      echo "!!! FAILED after $attempt attempts: $*"
      return 1
    fi
    echo "!!! Attempt $attempt failed, retrying in ${delay}s on a fresh GPU pick: $*"
    sleep $delay
    attempt=$((attempt + 1))
    delay=$((delay * 2))
  done
}

# Runs `uv run python "$@"` on the currently-freest GPU, retrying on failure.
# Honors $FORCE_GPU if set, so multiple tier scripts launched at the same
# moment don't all race pick_gpu and collide on the same "freest" card.
run_on_best_gpu() {
  local gpu
  gpu="${FORCE_GPU:-$(pick_gpu)}"
  echo ">>> [gpu $gpu] uv run python $*"
  run_retry env CUDA_VISIBLE_DEVICES="$gpu" uv run python "$@"
}
