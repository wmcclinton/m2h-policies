#!/bin/bash
# Second round: 5 Nm hips and knees, 3.5 Nm ankles, bigger network, 10 frames of memory. Usage: setsid nohup bash bhl/queue_robust2.sh &
cd "$(dirname "$0")/.." && mkdir -p runs/robust2
common="--gpu --task robust2 --envs 8192 --torque 5 --ankle 3.5 --history 9 --hidden 512 256 128"
train() {
  name=$1; shift
  [ -f runs/robust2/$name/DONE ] && return
  echo "$(date '+%F %T') START $name" >> runs/robust2/queue.txt
  if .venv/bin/python -W ignore bhl/train.py $common --out runs/robust2/$name "$@" > runs/robust2/$name.log 2>&1
  then touch runs/robust2/$name/DONE; echo "$(date '+%F %T') DONE $name" >> runs/robust2/queue.txt
  else echo "$(date '+%F %T') FAILED $name" >> runs/robust2/queue.txt; fi
}
train copy --iterations 150 --seed 1 --teacher policies/robust_memory_hip5/policy.onnx --copy 150 --std .2 --push-from 0 --push-ramp 150
train big  --iterations 6000 --seed 1 --lr 5e-5 --resume runs/robust2/copy/latest.pt --push-from -9999 --end-stops -2 -12 600
train wide --iterations 4000 --seed 2 --width .18 --end-stops -12 -12 1 --resume runs/robust2/big/checkpoint_02000.pt --lr 1e-4 --push-from -9999      # feet 18 cm apart
echo "$(date '+%F %T') QUEUE FINISHED" >> runs/robust2/queue.txt
