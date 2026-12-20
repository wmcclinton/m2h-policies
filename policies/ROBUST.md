# Robust stand-and-walk policies (simulation only, except one run below)

**On the real robot without shoulder weights, `robust_blend` shook while standing (Dec 20).** Details: [docs/robust-handoff.md](../docs/robust-handoff.md).

## Best so far: `robust_blend`

The average of the weights of `robust_filter` and `robust_calm` (below), made by `bhl/blend.py`; no training of its own, so there is no checkpoint. Same inputs
(450, `history_length: 9`), 4 / 4 / 3.5 Nm. Falls on random seeds that played no part in choosing it:

| Test | `robust_wide` | `robust_filter` | `robust_calm` | `robust_blend` |
|---|---|---|---|---|
| 19 sensor problems | 280 of 912 | 184 of 912 | 184 of 912 | 175 of 912 |
| Several problems at once, medium | 25 of 48 | 10 of 48 | 11 of 48 | 13 of 48 |
| About 7 shoves in 30 s, four conditions | 211 of 400 | 190 of 400 | 221 of 400 | 200 of 400 |
| Standing push of 0.3 / 0.4 m/s | 31% / 65% | 30% / 67% | 32% / 68% | 30% / 68% |
| Harness start, up to 4 degrees calibration error | 5 of 450 | 6 of 450 | 3 of 450 | 3 of 450 |
| RMS ankle pitch torque, standing / walking 0.2 m/s | 0.89 / 1.68 Nm | 0.66 / 1.67 Nm | 0.66 / 1.63 Nm | 0.63 / 1.66 Nm |
| RMS knee torque, standing / walking 0.2 m/s | 0.80 / 1.99 Nm | 1.20 / 2.08 Nm | 0.93 / 2.03 Nm | 1.03 / 2.04 Nm |

It is a balanced choice, not a clear win: the differences between the last three are within chance. The gain over `robust_wide` on sensors is not.
Videos against three older policies: [videos/round3/blend](../videos/round3/blend).
It never walks on the ankle end stops. Weak points: 4 degrees of encoder jitter or more (19 of 48), encoders all off by 9 degrees (20 of 48), and shoves with 10 lb per shoulder
(72 of 100 at 0.25 m/s). All results: [robust_blend/tests.txt](robust_blend/tests.txt).

On the robot, `python run_short_step.py --robot blend` selects it. In rehearsal (the robot's code, simulated motors) 5+5, 5+10 and 10+10 lb, and 5+10 and 10+10 lb with
4 degrees of calibration error, all passed: 20 s each without the harness. With uneven weight it drifted 0.7 to 0.9 m sideways in about 1.5 m.

## `robust_filter` and `robust_calm` (round three)

Round three, for noisy sensors (`bhl/queue_robust3.sh`). `robust_filter` continued from `robust_wide` with much worse sensors, while copying what `robust_wide` would do with
perfect ones. `robust_calm` continued from that with twice the penalty on jerky commands. Same inputs (450, `history_length: 9`) and the robot's normal limits,
4 / 4 / 3.5 Nm, in training and in every number here. Both walk without touching the ankle end stops.

| Test | `robust_memory` | `robust_wide` | `robust_filter` | `robust_calm` |
|---|---|---|---|---|
| 19 sensor problems, falls | 198 of 912 | 296 of 912 | 201 of 912 | 213 of 912 |
| Joint speed jitter of 2 rad/s | 14 of 48 | 36 of 48 | 7 of 48 | 11 of 48 |
| Gyro jitter of 25 deg/s | 32 of 48 | 35 of 48 | 19 of 48 | 18 of 48 |
| Encoder jitter of 2 / 4 degrees | 1 / 3 of 48 | 3 / 17 of 48 | 2 / 26 of 48 | 4 / 25 of 48 |
| Several at once, medium / hard | 17 / 46 of 48 | 27 / 48 of 48 | 11 / 43 of 48 | 13 / 42 of 48 |
| Standing push of 0.3 / 0.4 m/s, falls | not run | 31% / 65% | 30% / 67% | 32% / 68% |
| About 7 shoves of 0.25 / 0.3 m/s in 30 s, 5+5 lb | 3 / 18 of 100 | 6 / 30 of 100 | 3 / 24 of 100 | 6 / 40 of 100 |
| The same with 10+10 lb | 45 / 83 of 100 | 62 / 96 of 100 | 71 / 98 of 100 | 75 / 96 of 100 |
| RMS ankle pitch torque, standing / walking 0.2 m/s | not run | 0.89 / 1.68 Nm | 0.66 / 1.67 Nm | 0.66 / 1.63 Nm |
| RMS knee torque, standing / walking 0.2 m/s | not run | 0.80 / 1.99 Nm | 1.20 / 2.08 Nm | 0.93 / 2.03 Nm |
| Harness start, up to 4 degrees calibration error | not run | 5 of 450 | 6 of 450 | 3 of 450 |

The fall counts of `robust_filter` and `robust_calm` are too close to tell apart; `robust_calm` is preferred because it needs less torque.
`robust_memory` does as well on sensors, but only by leaning on the ankle end stops (see First round).
Weak points: 4 degrees of encoder jitter or more (the robot's logs show under about 0.1) and encoders all off by 9 degrees (22 of 48). Repeated shoves fell it
somewhat more often than `robust_wide` (217 against 194 of 400) and `robust_filter` (196). With 10 lb per shoulder every policy usually falls within seven shoves of 0.25 to 0.3 m/s. The sensor test is `bhl/noise_suite.py`; all results: [robust_calm/tests.txt](robust_calm/tests.txt), [robust_filter/tests.txt](robust_filter/tests.txt).

Where half of 40 robots are down, each factor raised every 8 s ([charts](../docs/limits/round3), [videos](../videos/round3/limits)):

| Factor | `robust_wide` | `robust_calm` |
|---|---|---|
| Weight on both shoulders / on the right with 5 lb left | 17.5 / 17.5 lb | 17.5 / 22.5 lb |
| Encoder offset / jitter | 14 / 6.25 degrees | 16 / 6.25 degrees |
| IMU tilt / jitter | 27 / 6.6 degrees | 34.5 / 8.1 degrees |
| Shoves / everything at once | 0.40 m/s / level 7 | 0.40 m/s / level 7 |

Four policies side by side, six clips including noisy sensors: [videos/round3/difficulty](../videos/round3/difficulty).

On the robot, `python run_short_step.py --robot calm` selects it with 4 / 4 / 3.5 Nm limits. In rehearsal (the robot's code, simulated motors) 5+5, 5+10 and 10+10 lb,
and 5+10 and 10+10 lb with 4 degrees of calibration error, all passed: 20 s each without the harness.

## `robust_wide` (round two)

Continued from the middle of the `robust_v2` run with an 18 cm stance, 4 Nm knees and twice the ankle penalty (`wide` in `bhl/queue_robust2.sh`).
Same inputs as `robust_v2` (450, `history_length: 9`). Both policies below are tested at the same limits, 5 / 4 / 3.5 Nm (hip / knee / ankle) unless noted.

| Test | `robust_v2` | `robust_wide` |
|---|---|---|
| Falls after a standing push of 0.3 / 0.4 m/s, mixed weights | 26% / 61% | 13% / 41% |
| The same at the robot's normal 4 / 4 / 3.5 Nm | 39% / 78% | 31% / 65% |
| RMS ankle pitch torque, standing / walking 0.2 m/s | 1.06 / 1.78 Nm | 0.92 / 1.74 Nm |
| RMS knee / hip torque, walking 0.2 m/s | 2.25 / 2.80 Nm | 1.99 / 3.03 Nm |
| Falls without pushes | 0 of 198 | 0 of 198 |
| Harness start, up to 4 degrees calibration error | 0 of 450 | 14 of 450, all when released 2 cm above the ground |
| Walking with ankles at the stop | 0% | 0% |

Weak points: release it only with its feet on the ground; walks 0.15 m/s when told 0.1; turns while stepping sideways; with 10 lb per shoulder a 0.4 m/s push
fells 16 of 20. More than about 5 degrees of encoder jitter fells both round two policies, `legs_step` takes 9. All results: [robust_wide/tests.txt](robust_wide/tests.txt).

Where they break, each factor raised every 8 s: [charts](../docs/limits/round2), [videos](../videos/round2/limits).

On the robot, `python run_short_step.py --robot wide` selects it with 4 / 4 / 3.5 Nm limits. In rehearsal (the robot's code, simulated motors) 5+5, 5+10, and 5+10 and 10+10 lb with 4 degrees of calibration error passed, 23 s each. 10+10 lb without it passed 3 of 4; one run was stopped by the launcher after 14 s for a late control loop (timing, not a fall).

**Side by side at 4 / 4 / 3.5 Nm for every policy**, falls ([all six policies](../videos/round2/all-policies), [four policies by difficulty](../videos/round2/difficulty)):

| Test | `legs_step` | `robust_memory` | `robust_v2` | `robust_wide` |
|---|---|---|---|---|
| 5+5, 10+10 or 5+10 lb, stand and walk | 11 of 90 | 0 of 90 | 0 of 90 | 0 of 90 |
| Encoders off by up to 6 / 9 degrees | 10 / 25 of 30 | 0 / 11 of 30 | 0 / 6 of 30 | 0 / 7 of 30 |
| Seven shoves in 30 s, 0.2 / 0.3 / 0.4 m/s | 1 / 9 / 29 of 30 | 0 / 6 / 26 of 30 | 0 / 10 / 30 of 30 | 0 / 6 / 29 of 30 |
| Everything at once, expected / hard | 15 / 29 of 30 | 1 / 20 of 30 | 4 / 29 of 30 | 5 / 28 of 30 |

At these limits `robust_memory` is still ahead with everything at once, but it leans on the ankle end stops (see First round), which the real robot should not do.

## `robust_v2`

512-256-128 network, 10 frames of memory (450 inputs, `history_length: 9`), trained at 5 / 5 / 3.5 Nm (hip / knee / ankle) by `bhl/queue_robust2.sh` (`long`).
It walks without touching the ankle end stops, knees bent about 13 degrees. Simulation only; no robot config.

| Test | `robust_memory_hip5` | `robust_v2` |
|---|---|---|
| Walking with ankles at the stop | 91 to 95% of the time | 0% |
| Bad sensors, standing and walking | 2 of 180 fell | 0 of 180 |
| Harness start, up to 4 degrees calibration error | 9 of 450 | 0 of 450 |
| Pushed 0.3 m/s, 10 lb per shoulder | 3 of 20 (using the stop) | 2 of 20 |
| Pushed 0.4 m/s, 10 lb per shoulder | 15 of 20 (using the stop) | 18 of 20 |

**Less torque:** with 4 Nm hips and knees and only 2.5 Nm ankles it still passed every standing and walking test without pushes, except 2 of 18 staggered starts.
Push recovery is what extra torque buys: falls at 0.3 m/s were 18% at 5 / 5 / 3.5 Nm, 39% at 4 / 4 / 3.5 and 62% at 4 / 4 / 2.5.

Weak points: forward pushes, 0.22 to 0.26 m/s when told 0.3, and walking sideways also turns it slightly. All results: [robust_v2/tests.txt](robust_v2/tests.txt).
Push directions and use of the stop: `bhl/tools/catch.py`.

## First round

One policy stands and walks with 5 to 10 lb on each shoulder, drifting encoders and a noisy IMU. Each is iteration 3000 of its run.

| Folder | Inputs | Hip / knee / ankle limit | Falls in 306 trials |
|---|---|---|---|
| `robust_memory` (best of round one) | 225: last 4 frames, needs `history_length: 4` on the robot | 4 / 4 / 3.5 Nm | 92 |
| `robust_plain` | 45, same as the older policies | 4 / 4 / 3.5 Nm | 95 |
| `robust_memory_hip5` (comparison, above the normal hip limit) | 225 | 5 / 4 / 3.5 Nm | 87 at 5 Nm, 102 at 4 Nm |
| `legs_step` (older) | 45 | 4 / 4 / 3.5 Nm | 157 |

Nearly all falls are in the push tests (0.4 to 0.8 m/s). With 10 lb per shoulder, `robust_memory` fell in 0 of 20 trials at
0.2 m/s, 9 of 20 at 0.3 m/s and 17 of 20 at 0.4 m/s. Raising only its hip limit to 5 Nm gave 4 of 20 at 0.3 m/s.

**Known problem: they lean on the ankle end stops.** While walking, and while standing afterwards, both ankles sit within 3 degrees of
their -45 degree stop over 90% of the time, with the knees bent about 48 degrees. `legs_step` does the same, and these policies were
trained from it. The stop carries weight for free in simulation, so ankle torques and walking results look better than they should, and
on the robot it would load the joint's hard stop. Quiet standing is not affected, but
**push recovery is**: with the stop moved to -60 degrees, `robust_memory_hip5` falls in 68% instead of 21% of standing 0.4 m/s pushes
(training simulation, under 13 lb in total), and nearly always when pushed forward. Read the push results above and in the videos with that in mind. The second round (`--task robust2`) trains against it.

Videos, old against new, 12 robots per policy under the same conditions: [videos/robust](../videos/robust) (made by `bhl/film_robust.py`).

On the robot, `python run_short_step.py --robot robust` selects `robust_memory`. The robot's own code ran it in rehearsal with simulated
motors: 5+5 lb and 10+10 lb passed. One rehearsal with 5+10 lb and 4 degrees of calibration error on every joint fell. Over 30 random
calibration errors per case (`bhl/harness_suite.py`), it fell in 2 of 240 uneven or heavy starts with that error; `legs_step` fell in 65.

Test: `python bhl/robust_suite.py policies/robust_memory/policy.onnx`. Train: `bhl/queue_robust.sh`. The two memory runs continued from
a 600-iteration run that is not in the repo; without it, use `--seed-policy policies/legs_step/policy.onnx --push-from 50 --push-ramp 300`.
