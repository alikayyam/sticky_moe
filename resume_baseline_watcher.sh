#!/usr/bin/env bash
# v2: longer grace period (checkpoint load over NFS can exceed 25s, which
# caused a false-positive "resumed" on the previous attempt -- the process
# was still mid-torch.load when checked, then died moments later when a
# THIRD different contending process grabbed GPU memory).
BACKOFF=30
MAX_BACKOFF=300

while true; do
  FREE_GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2 > 9500 {print $1; exit}')
  if [ -z "$FREE_GPU" ]; then
    sleep "$BACKOFF"
    BACKOFF=$(( BACKOFF < MAX_BACKOFF ? BACKOFF * 2 : MAX_BACKOFF ))
    continue
  fi

  echo "$(date): trying GPU $FREE_GPU"
  setsid env CUDA_VISIBLE_DEVICES=$FREE_GPU uv run python train.py --variant baseline --model xlarge --dataset slimpajama \
    --batch_size 8 --max_steps 800000 --eval_interval 15000 --log_interval 500 --ckpt_interval 8000 --resume \
    --out_dir out_slimpajama < /dev/null > slimpajama_baseline.log 2>&1 &
  disown
  sleep 75

  REAL_PID=$(pgrep -f "\.venv/bin/python3 train\.py --variant baseline --model xlarge" | tail -1)
  if [ -n "$REAL_PID" ] && kill -0 "$REAL_PID" 2>/dev/null && grep -q "resuming from step" slimpajama_baseline.log; then
    echo "BASELINE_RESUMED_ON_GPU_${FREE_GPU}_PID_${REAL_PID}"
    exit 0
  fi

  echo "$(date): attempt on GPU $FREE_GPU failed (likely OOM race), backing off ${BACKOFF}s"
  pkill -9 -f "\.venv/bin/python3 train\.py --variant baseline --model xlarge" 2>/dev/null
  sleep "$BACKOFF"
  BACKOFF=$(( BACKOFF < MAX_BACKOFF ? BACKOFF * 2 : MAX_BACKOFF ))
done
