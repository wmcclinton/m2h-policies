# Robust stand-and-walk policies (simulation only, none tested on the robot)

One policy stands and walks with 5 to 10 lb on each shoulder, drifting encoders and a noisy IMU. Each is iteration 3000 of its run.

| Folder | Inputs | Hip / knee / ankle limit | Falls in 306 trials |
|---|---|---|---|
| `robust_memory` (recommended) | 225: last 4 frames, needs `history_length: 4` on the robot | 4 / 4 / 3.5 Nm | 92 |
| `robust_plain` | 45, same as the older policies | 4 / 4 / 3.5 Nm | 95 |
| `robust_memory_hip5` (comparison, above the normal hip limit) | 225 | 5 / 4 / 3.5 Nm | 87 at 5 Nm, 102 at 4 Nm |
| `legs_step` (older) | 45 | 4 / 4 / 3.5 Nm | 157 |

Nearly all falls are in the push tests (0.4 to 0.8 m/s). With 10 lb per shoulder, `robust_memory` fell in 0 of 20 trials at
0.2 m/s, 9 of 20 at 0.3 m/s and 17 of 20 at 0.4 m/s. Raising only its hip limit to 5 Nm gave 4 of 20 at 0.3 m/s.

Test: `python bhl/robust_suite.py policies/robust_memory/policy.onnx`. Train: `bhl/queue_robust.sh`. The two memory runs continued from
a 600-iteration run that is not in the repo; without it, use `--seed-policy policies/legs_step/policy.onnx --push-from 50 --push-ramp 300`.
