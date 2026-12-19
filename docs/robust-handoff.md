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

## Running now on the PC (started detached, they survive the end of any session)

| Job | Log | Expected |
|---|---|---|
| `bhl/queue_robust2.sh`: `big` (6000 iterations), then `wide` (4000, feet 18 cm apart) | `runs/robust2/queue.txt`, `runs/robust2/big.log`, `big/progress.csv` | `big` about 1 PM, `wide` about 4 PM |
| `bhl/film_difficulty.py`: five 37 s videos | `runs/diff/log.txt`, fall counts in `runs/diff/falls.json` | about 8:30 AM |

Progress table: `bash runs/tools/prog2.sh big`. Start other PC jobs with `bash runs/tools/bg.sh LOG COMMAND...` (detached, low priority).

## Main open problem: the ankle end stops

Every walking policy so far, `legs_step` included, walks with both ankles on their -45 degree stop over 90% of the time and stays there when it
stands afterwards. `big` tries to train this away: the `near_limit` weight goes from -2 to -12 over iterations 0 to 600. At iteration 151 it had
**not** started to work: `stop_walk` in `progress.csv`, the share of walking robots with a joint on a stop, was still 0.86. **Check it again at about
iteration 600.** If it is still above roughly 0.5, stop the queue and change the approach. Ideas, none tried yet:

- train with the ankle stop moved out of reach (for example -60 degrees), so that leaning on it gives no support, and keep the penalty from -38 degrees
- start from a policy that does not have this gait, or train walking from scratch, instead of copying `robust_memory_hip5`
- penalise knee bend beyond about 35 degrees while walking

Measure finished policies with `runs/tools/limits2.py NAME=policy.onnx,HIP`.

## Next steps

1. Report the five videos, copy them from `runs/diff` to `videos/difficulty`, commit.
2. Check `stop_walk` as above.
3. Choose checkpoints by test, not by training reward: `bhl/robust_suite.py X.onnx --hip 5 --knee 5`, `bhl/harness_suite.py`, `runs/tools/final2.py`
   (push table), `limits2.py`. Compare with `robust_memory` and `robust_memory_hip5`. For a fair comparison also test those at 5 Nm.
4. Film the best one with `film_difficulty.py NAME=policy.onnx,5,5,3.5 ...`, rehearse it (`bhl/rehearse.py`, on an idle machine), add a robot config with
   `history_length: 9`, commit.

## Robot

- Nothing from this work is installed or has run on the robot. Agents must not enable motors.
- **Left hip roll motor (ID 3)**: on 2026-12-18 it stayed in damping after an idle command, with an undefined error flag 0x2000. A person should support
  the robot, cut motor power and inspect the motor and wiring. Then re-read the modes and recalibrate both legs.
- Do not walk the robot with the current policies, because of the end stops.

## Lessons from this round

- When PPO takes over from copying, use a new optimizer. With the old one the first update changed the policy 10,000 times too much and it never recovered.
- Holding the trunk by resetting its position 25 times a second makes 79% of robots fall on release. `_harness()` uses a spring.
- Run PC jobs detached: the Wi-Fi drops now and then, and it kills jobs tied to an SSH session.
