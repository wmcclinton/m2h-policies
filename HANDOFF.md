# Handoff, 2026-12-16 afternoon

For the agent and people continuing on James's PC. Read this, then [AGENTS.md](AGENTS.md) and [docs/run-on-robot.md](docs/run-on-robot.md).

## Where things stand

- Two policies that stand and take short steps are finished: **legs** (v1.0 legs, 5 lb on each shoulder) and **hybrid** (v1.0 legs, v1.5
  torso and arms). Each fell in 4 of 300 simulated trials, at 4 Nm and 5 Nm on hips and knees. Ankles are limited to 3.5 Nm on both.
- The robot's own control code ran both against simulated motors without errors.
- **Nothing has run on the real robot.** No motor has been powered during this work.
- Nothing is running now: no training, no tests, GPU idle.

## Where things are

| Place | What |
|---|---|
| James's PC, `~/standwalk` | This repo, with a working `.venv`. Extra, not in git: `runs/bhl/`, every training run and log |
| Robot, `~/standwalk` | Clone of this repo |
| Robot, `~/Berkeley-Humanoid-Lite` | Launcher `run_short_step.py`, both policies and both configs installed, checksums match. Not executed |
| Willie's laptop, `Documents/GitHub/standwalk` | Original of this repo |
| Willie's laptop, `m2h/Metal2Humanoid/simulation/videos` | Copies of the videos |

## Not done

1. **Not on GitHub.** It needs an empty repo created by Willie. On both machines `origin` is a local bare repo, `~/standwalk_repo.git`.
   Once there is a URL: `git remote set-url origin <URL> && git push -u origin main`. Ask Willie about public or private, and do not push
   with someone else's account without asking them.
2. **The offline check has not been run on the robot computer itself**, only on copies of its code. Do this first. It opens no motor
   or sensor connection: `cd ~/Berkeley-Humanoid-Lite && source .venv/bin/activate && python run_short_step.py`, then again with `--robot hybrid`.
3. **The CAN adapters, IMU and gamepad were unplugged** when last checked, at 13:30. Calibration is from 2026-10-30 and must be redone.
4. **The hybrid has no arm controller in this repo.** Something else must hold the arms still. See section 6 of the robot guide.

## Tonight, in order

1. Offline check on the robot (above).
2. A person follows [docs/run-on-robot.md](docs/run-on-robot.md) with the **legs** policy, in a harness. An agent must not enable motors.
3. Keep every `~/Berkeley-Humanoid-Lite/short_step_logs/*.csv`, with a note of what happened.
4. Compare the logs with `python bhl/rehearse.py --robot legs`, adjust the randomisation in `bhl/gpu_env.py` and `bhl/env.py`, and retrain.

## Watch for

- The policies' weakest points in simulation: pushes of 0.4 m/s while standing, and for the hybrid, arms moving at low torque.
- The legs policy drifts sideways, about 0.7 m over 2.7 m. The launcher cannot steer.
- Rehearsal must run on an idle computer, or it stops with `Control loop gap exceeded 80 ms`.
- The robot computer and James's PC get their addresses by DHCP. Run `ip addr show` on the machine if SSH stops working.
