#!/bin/bash
# Fourth round: stand calmly, also without shoulder weights. On the real robot without weights, robust_blend shook at 3.4 Hz with targets jumping
# 7.4 degrees per step (2026-12-20). 4 / 4 / 3.5 Nm. Usage: setsid nohup nice bash bhl/queue_robust4.sh &
cd "$(dirname "$0")/.." && mkdir -p runs/robust4
common="--gpu --task robust2 --envs 8192 --torque 4 --ankle 3.5 --history 9 --hidden 512 256 128 --width .18 --ankle-stop -1.05 --end-stops -4 -4 1 --push-from -9999 --track-width .02 --level-down .03"
rewards="progress=3 catch_step=4 ankle_effort=-.2 knee_effort=-.1"
train() {
  name=$1; shift
  [ -f runs/robust4/$name/DONE ] && return
  echo "$(date '+%F %T') START $name" >> runs/robust4/queue.txt
  if .venv/bin/python -W ignore bhl/train.py $common --out runs/robust4/$name "$@" > runs/robust4/$name.log 2>&1
  then touch runs/robust4/$name/DONE; echo "$(date '+%F %T') DONE $name" >> runs/robust4/queue.txt
  else echo "$(date '+%F %T') FAILED $name" >> runs/robust4/queue.txt; fi
}
# A third of the robots carry nothing, the rest .3 to 10.5 lb a side; motor targets arrive up to 60 ms late; moving while undisturbed costs.
train quiet --iterations 3000 --seed 41 --lr 1e-4 --noise .5 --resume policies/robust_calm/checkpoint.pt --reset-std .2 --level-start .25 --load .3 10.5 --bare .35 --max-delay 15 --reward $rewards action_rate=-.12 quiet=-.3
echo "$(date '+%F %T') QUEUE FINISHED" >> runs/robust4/queue.txt
