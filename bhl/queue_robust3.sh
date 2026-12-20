#!/bin/bash
# Third round: much worse sensors (--noise), at the robot's normal 4 / 4 / 3.5 Nm. Usage: setsid nohup bash bhl/queue_robust3.sh &
cd "$(dirname "$0")/.." && mkdir -p runs/robust3
common="--gpu --task robust2 --envs 8192 --torque 4 --ankle 3.5 --history 9 --hidden 512 256 128 --width .18 --ankle-stop -1.05 --end-stops -4 -4 1 --push-from -9999 --track-width .02 --level-down .03"
train() {
  name=$1; shift
  [ -f runs/robust3/$name/DONE ] && return
  echo "$(date '+%F %T') START $name" >> runs/robust3/queue.txt
  if .venv/bin/python -W ignore bhl/train.py $common --out runs/robust3/$name "$@" > runs/robust3/$name.log 2>&1
  then touch runs/robust3/$name/DONE; echo "$(date '+%F %T') DONE $name" >> runs/robust3/queue.txt
  else echo "$(date '+%F %T') FAILED $name" >> runs/robust3/queue.txt; fi
}
# Calmer motor targets (action_rate) make the policy average its ten readings instead of chasing the jitter.
train noisy --iterations 650 --seed 31 --lr 1e-4 --noise 1 --resume policies/robust_wide/checkpoint.pt --reset-std .25 --level-start .25 --reward progress=3 catch_step=4 ankle_effort=-.2 knee_effort=-.1 action_rate=-.06
# 'noisy' stalled: falls from noise also lowered the calibration-error level. Now each has its own level, and the policy imitates what robust_wide would do
# with normal sensors while it sees the bad ones.
train filter --iterations 650 --seed 32 --lr 1e-4 --noise 1 --resume runs/robust3/noisy/latest.pt --reset-std .22 --level-start .25 --guide policies/robust_wide/policy.onnx --guide-clean --guide-weight 1 2500 --reward progress=3 catch_step=4 ankle_effort=-.2 knee_effort=-.1 action_rate=-.06
# At this noise level 'filter' saw at most 0.6 degrees of encoder jitter. From here jitter grows in proportion to the level, and each robot has half of the problems.
train filter2 --iterations 3500 --seed 33 --lr 1e-4 --noise 1 --resume runs/robust3/filter/latest.pt --level-start .25 --guide policies/robust_wide/policy.onnx --guide-clean --guide-weight 1 3000 --reward progress=3 catch_step=4 ankle_effort=-.2 knee_effort=-.1 action_rate=-.06
# Encoder jitter of 4 degrees still shook the motor targets by 7 degrees per step. Twice the price for changing them, and no imitation any more.
train calm --iterations 3000 --seed 34 --lr 1e-4 --noise 1 --resume runs/robust3/filter2/latest.pt --level-start .25 --reward progress=3 catch_step=4 ankle_effort=-.2 knee_effort=-.1 action_rate=-.12
# 'calm' scored like 'filter2' with less torque: the sensor score had stopped improving. Twice the memory (20 frames, 0.8 s) gives more readings to average.
# Result: no better on sensors, worse on shoves. Rejected.
train memory20 --history 19 --iterations 3000 --seed 35 --lr 1e-4 --noise 1 --resume runs/robust3/calm/latest.pt --level-start .25 --guide policies/robust_calm/policy.onnx --guide-clean --guide-weight 1 2000 --reward progress=3 catch_step=4 ankle_effort=-.2 knee_effort=-.1 action_rate=-.12
echo "$(date '+%F %T') QUEUE FINISHED" >> runs/robust3/queue.txt
