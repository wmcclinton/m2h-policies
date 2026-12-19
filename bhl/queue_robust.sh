#!/bin/bash
# Trains the robust stand-and-walk policies one after another. Usage: setsid nohup bash bhl/queue_robust.sh &
cd "$(dirname "$0")/.." && mkdir -p runs/robust
common="--gpu --task robust --seed-policy policies/legs_step/policy.onnx --envs 8192 --iterations 3000 --push-from 200 --push-ramp 1500 --torque 4 --ankle 3.5"
train() {
  name=$1; shift
  [ -f runs/robust/$name/DONE ] && return
  echo "$(date '+%F %T') START $name" >> runs/robust/queue.txt
  if .venv/bin/python -W ignore bhl/train.py $common --out runs/robust/$name "$@" > runs/robust/$name.log 2>&1
  then touch runs/robust/$name/DONE; echo "$(date '+%F %T') DONE $name" >> runs/robust/queue.txt
  else echo "$(date '+%F %T') FAILED $name" >> runs/robust/queue.txt; fi
}
train memory   --history 4 --seed 1
train plain    --history 0 --seed 1
train memory_hip5 --history 4 --seed 1 --hip 5
echo "$(date '+%F %T') QUEUE FINISHED" >> runs/robust/queue.txt
