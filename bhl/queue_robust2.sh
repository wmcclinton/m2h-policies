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
# The penalty alone (--end-stops -2 -12 600) did not get the ankles off their -45 degree stops. With the stop at -60 degrees, leaning on it holds nothing up.
free="--ankle-stop -1.05 --end-stops -4 -4 1 --push-from -9999"
train free --iterations 700 --seed 1 --lr 5e-5 --resume runs/robust2/copy/latest.pt $free
# By then the ankles were off the stops, but it stood still when told to walk. 'walk' then stepped in place. Learning to walk in easy conditions, and
# paying for progress in the wanted direction, worked: gait_a and gait_c (4096 robots).
train walk --iterations 800 --seed 3 --lr 1e-4 --resume runs/robust2/free/latest.pt --ankle-stop -1.05 --end-stops -4 -4 1 --push-from 1000000 --track-width .05 --reset-std .35 --reward stuck=-8 air_time=6
easy="--easy --envs 4096 --ankle-stop -1.05 --end-stops -4 -4 1 --push-from 1000000 --track-width .06 --lr 1e-4"
train gait_a --iterations 250 --seed 5 --resume runs/robust2/walk/latest.pt $easy --reset-std .35 --reward stuck=-6 air_time=5 progress=0
train gait_c --iterations 600 --seed 7 --resume runs/robust2/gait_a/latest.pt $easy --reset-std .4 --reward stuck=-6 air_time=5 progress=5
train full --iterations 5000 --seed 8 --lr 1e-4 --resume runs/robust2/gait_c/latest.pt $free --track-width .02 --reward progress=3
train wide --iterations 4000 --seed 2 --lr 1e-4 --width .18 --resume runs/robust2/full/checkpoint_02000.pt $free --track-width .02 --reward progress=3      # feet 18 cm apart
echo "$(date '+%F %T') QUEUE FINISHED" >> runs/robust2/queue.txt
