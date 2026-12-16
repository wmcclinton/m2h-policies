# What we did, and why

Work done on 2026-12-16. All results are from simulation.

## Goal

A policy that stands and takes short steps, on two bodies: the v1.0 legs with a 5 lb weight on each shoulder, and then the
v1.0 legs with the v1.5 upper body. Ankle motors must stay below 4 Nm. The result must run with the robot's existing software.

## What we started from

The robot already had `policy_biped_4Nm`, trained by the lab for the bare legs at 4 Nm. In our simulator it walks well on
the bare legs: no falls, 0.45 m/s when asked for 0.5. With more weight it does not:

| Existing policy, 12 trials each | Standing | Standing, pushed 0.4 m/s | Walking 0.3 m/s |
|---|---|---|---|
| Bare legs | 0 falls | 0 falls | 0 falls |
| Legs with 2 × 5 lb, 4 Nm | 0 falls | 10 falls | 12 falls |
| Hybrid, 4 Nm | 0 falls | not tested | 12 falls |

## Decisions

| Decision | Reason |
|---|---|
| Same inputs, outputs and network size as the existing policy | Drops into the robot's `RlController` and launcher unchanged |
| Start from the existing policy's weights | It already balances, and walks on the bare legs |
| Ankle limit 3.5 Nm, set in simulation **and** on the motors | A margin below 4 Nm. Going above is impossible, not just penalised |
| Legs: 4 Nm on hips and knees | What the robot uses today |
| Hybrid: trained at 6 Nm, run at 5 Nm | 5 Nm was the lowest limit that stayed robust. See below |
| Separate test simulator | Different time step and motor model from training, so it catches policies that exploit the trainer |
| Rehearsal with the robot's real code | Catches wrong motor IDs, signs, offsets and units, which a normal simulation cannot |

## How the training works

- PPO, 8192 robots at once in MuJoCo Warp: about 415,000 steps per second for the legs and 300,000 for the hybrid on an RTX 5090.
- The policy runs at 25 Hz. Inputs (45): command 3, angular velocity 3, gravity direction 3, joint angle minus default 12,
  joint speed 12, previous action 12. Target angle = default + 0.25 × output, sent to a kp 20, kd 2 controller.
- Every simulated robot is different: floor grip 0.4–1.2, motor gains ±15–20%, 0–40 ms delay, joint friction, body weight,
  weights ±15% and up to 3 cm out of place, **joint offsets up to ±2° and IMU tilt up to ±2°** (calibration is done by eye),
  sensor noise, random pushes, and for the hybrid, moving arms.
- Left and right are treated as mirror images.

| Run | Start | Length | Time |
|---|---|---|---|
| `legs_step` | existing 4 Nm policy | 500 iterations on a laptop CPU | about 23 min |
| `legs_step_gpu` | above | 3000 iterations, ankle effort penalised | 24 min |
| `legs_step_v2` → **`policies/legs_step`** | above | 1500 iterations, harder pushes, joint limits penalised | about 12 min |
| `hybrid_step` → **`policies/hybrid_step`** | legs policy | 3000 iterations at 6 Nm | 33 min |

## Results

Falls in 20 trials each, with 20 ms delay and sensor noise unless stated. Full tables: `policies/*/tests.txt`.

| Test | Legs, 4 Nm | Hybrid, 6 Nm | Hybrid, 5 Nm | Hybrid, 4 Nm |
|---|---:|---:|---:|---:|
| Stand | 0 | 0 | 0 | 0 |
| Stand, pushed 0.3 m/s | 0 | 0 | 0 | 3 |
| Stand, pushed 0.4 m/s | 4 | 1 | 3 | 15 |
| Forward 0.10, 0.15 and 0.20 m/s (60 trials) | 0 | 0 | 0 | 0 |
| Backward, sideways, turning (60 trials) | 0 | 0 | 0 | 0 |
| Forward, pushed 0.3 m/s, 40 ms delay | 0 | 0 | 0 | 1 |
| Forward, slippery floor | 0 | 0 | 0 | 0 |
| Forward, 1 kg heavier | 0 | 0 | 0 | 0 |
| Stand, arms swinging | – | 0 | 1 | 20 |
| Forward, arms swinging | – | 0 | 0 | 20 |
| **All 300 trials** | **4** | **1** | **4** | **59** |

In rehearsal with the robot's own code, both stood and stepped for 23 seconds out of the harness and moved about 2.8 m.

## What we learned

- **Standing still is an easy trap.** With heavy pushes from the start, the policy learned never to lift a foot. Adding pushes
  gradually and penalising "told to move, but both feet down" fixed it.
- **The hip motors limit this robot.** Holding still on one leg takes about 6.7 Nm at the hips of the hybrid. At 4 Nm it gets
  by with quick steps, and has nothing left for disturbances.
- **Stopping the joint-limit problem needed its own penalty.** An earlier version aimed past a joint limit in about 70% of
  walking steps. The final one does so in about 15%, and the launcher cuts those back.

## Not known yet

- Whether any of this works on the real robot.
- How long the motors and printed gearboxes can hold these torques. Nobody has measured it.
- Real joint friction, delay and IMU alignment. The logs from the first runs will show.
- The hybrid's real weight and balance. Its pelvis adapter is not modelled.
