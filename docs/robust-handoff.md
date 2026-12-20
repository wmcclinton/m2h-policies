# Robust policies: handoff, 2026-12-19, 8:15 AM

Work moved from Willie's Mac to the GPU PC (RTX 3060). Read this, [AGENTS.md](../AGENTS.md) and [policies/ROBUST.md](../policies/ROBUST.md).
Addresses and other private notes are in `runs/NOTES_LOCAL.md` on the PC (not in git). Everything here is simulation only.

## What Willie asked for

1. One stand-and-walk policy that copes with encoder drift and IMU noise, harder pushes, and 5 to 10 lb on each shoulder (also uneven),
   and that brings its feet back to a centred, ready stance. Reasonable knee and ankle torque.
2. Videos of all policies against the old one: done, `videos/robust`.
3. Even better policies: torque may go up slightly everywhere **except the two ankle motors of each leg (3.5 Nm)**, longer training, more variation.
4. Longer, more descriptive videos: 5 + 5 lb, 10 + 10 lb, uneven weight, how much encoder and IMU error, how hard the pushes are, all at once.
5. Regular progress reports. Heavy work belongs on the PC, not the Mac.

## Status, Dec 19, 8 PM

Round two's best policy: `policies/robust_wide` (robot launcher: `--robot wide`, 4 / 4 / 3.5 Nm), results in [policies/ROBUST.md](../policies/ROBUST.md).
Videos: [videos/round2](../videos/round2). **The user wants minimal torque, above all on the ankles: never raise the limits** (this replaces point 3 above).
Start long PC jobs detached and at low priority.

## Round three, noisy sensors: status Dec 20, 3:30 AM

Asked for by the user: more robust, above all to noisy sensors, at the normal 4 / 4 / 3.5 Nm. `bhl/queue_robust3.sh` runs `noisy`, `filter`, `filter2`, `calm`.
`filter2` became `policies/robust_filter`, `calm` became `policies/robust_calm`, also rehearsed (`--robot calm`).
**Current pick: `policies/robust_blend`**, the average of those two (`bhl/blend.py`; robot launcher: `--robot blend`, rehearsed).
`memory20`, from `calm` with twice the memory (20 frames), was no better and is rejected: 226 of 912 sensor falls (`calm` 213), 247 of 400 under repeated
shoves (217), 14 of 450 harness starts (3). More training on noise and more memory no longer help the sensor score.
Videos: `videos/round3`. Test repeated shoves too (`bhl/tools/shoves.py`): `calm` is slightly worse there than `robust_wide`, which single pushes did not show.

- Noise needs its own difficulty level. Sharing one with calibration error made falls from noise lower both (`noisy`).
- Copying `robust_wide` on clean sensors teaches filtering (`--guide-clean`).
- The robot's logs of Dec 18 show little noise: encoders under about 0.1 degrees, no measurable IMU delay, the gyro perhaps 25% too fast. They are short and
  partly from a harness, so worse noise in real walking is not ruled out.

## Ankle end stops and pushes: status on Dec 19, 12:35 PM

Every policy up to round one walks with both ankles on their -45 degree stop over 90% of the time. They also use it to survive pushes while standing: with the
stop at -60 degrees, round one's best policy falls in 68% instead of 21% of 0.4 m/s pushes with light weights.

Round two trains with the stop at -60 degrees. `gait_a` and `gait_c` (easy conditions, reward for progress) gave a walk that never touches the real stop, with
knees bent about 13 to 18 degrees. `full` added the hard conditions and kept that walk, but push recovery stalled and it was stopped at iteration 2150.
Trials from there, in `runs/robust2/trial` (400 iterations, 4096 robots each):

- `pushA`: `--level-down .03 --reset-std .3 --reward catch_step=4`. Slightly better. Without the stop's help it already beats round one.
- `pushB`: also imitates round one after pushes. Worse.
- `pushC`: more of `pushA`. `pushD`: the same with `--com-x -.042`, weight over the ankle joint instead of 2 cm behind the foot centre. Reason: forward
  pushes cause most falls, and two 3.5 Nm ankles can move the support only 3 to 4 cm from the ankle joint.

`pushD` only traded forward falls for backward ones. `long` (4000 iterations from `pushC`) became `policies/robust_v2`. `wide` (18 cm stance, 4 Nm knees, twice the
ankle penalty) became `policies/robust_wide`.

## Limits

`bhl/film_limits.py` raises one factor every 8 s until the robots fall. Charts: [docs/limits](limits). Videos: `videos/limits` and `videos/difficulty` on
the PC, not in git (150 MB). Weak points of round one: shoves and IMU jitter, where it is no better than `legs_step`.

## Next steps

1. Fix the hardware fault below, then a person tries `--robot blend` in a harness, lowered until the feet carry the weight.
2. Compare the first `short_step_logs/*.csv` with a rehearsal, and adjust the training randomisation to what the real sensors do.
3. Ideas if more training is wanted: encoder jitter, release from 2 cm above the ground, speed accuracy at 0.1 m/s.

## Robot

- Nothing from this work is installed or has run on the robot. Agents must not enable motors.
- **Left hip roll motor (ID 3)**: on 2026-12-18 it stayed in damping after an idle command, with an undefined error flag 0x2000. A person should support
  the robot, cut motor power and inspect the motor and wiring. Then re-read the modes and recalibrate both legs.
- Do not walk the robot with `legs_step` or a round one policy, because of the end stops.

## Lessons from this round

- When PPO takes over from copying, use a new optimizer. With the old one the first update changed the policy 10,000 times too much and it never recovered.
- Holding the trunk by resetting its position 25 times a second makes 79% of robots fall on release. `_harness()` uses a spring.
- Run PC jobs detached: the Wi-Fi drops now and then, and it kills jobs tied to an SSH session.
