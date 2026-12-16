# Guarded standing test

This is a **separate launcher**, not a patch to `Humanoid`. Keep this folder in
the Berkeley-Humanoid-Lite repository root. Use `run_standing_guarded.py` to get
these protections. The old `run_locomotion_checked.py` does not acquire them.
No calibration files, firmware flash, supply settings, or old scripts are changed.

## Installation and first checks

With the robot securely supported, motor torque disabled, and all other CAN/IMU
applications stopped:

```bash
cd ~/Berkeley-Humanoid-Lite
source .venv/bin/activate
unzip ~/Downloads/guarded_standing.zip -d .
python guarded_standing/run_standing_guarded.py
```

The default mode validates calibration, ONNX shape/inference, and MJCF limits.
It opens **no CAN or serial port**. It uses the installed numpy, PyYAML,
onnxruntime and MuJoCo packages; live checks additionally use python-can and pyserial.

Then check the *new I/O path* with powered sensor electronics but disabled torque:

```bash
python guarded_standing/run_standing_guarded.py --read-only --seconds 10
```

This path sends only SDO read requests and performs no actuator configuration,
mode changes, heartbeats, or target writes. The `sent` column is `--`.
Do not run it alongside the older preflight, viewer, tuner, or hardware controller.
Send any fault and `guarded_standing_logs/<timestamp>/events.log` for review.
The printed model limits are software bounds, **not verified mechanical stops**.

Test keyboard input without robot connections:

```bash
python guarded_standing/run_standing_guarded.py --keyboard-test
```

## What changed

- Fresh checksummed IMU gyro and quaternion packets, independently timed.
- A fresh SDO position and velocity reply from all 12 joints before each target
  batch. Missing feedback immediately aborts instead of reusing a previous value.
- Bounded CAN sends/receives, serial backlog rejection, and loop deadline checks.
- Preserves the confirmed calibrated IDs, signs, buses, and offsets. Loads the
  current `calibration_standing.yaml`, or `BHL_CALIBRATION` / `--calibration`.
- Starts in IDLE with torque disabled; `i` enables position holding at the
  measured pose, then gradually approaches the initial target.
- Model target bounds, a target-speed limit, and tracking-error/jump checks.
- `r` is allowed only from a reached, settled initial target, then uses a smooth
  five-second blend. No automatic progression from initialization to policy.
- Every actual outgoing target goes through the guard, with sensor-age/deadline
  checks between joint sends. Stop keys take priority over start keys.
- Ctrl+C, Ctrl+Z, terminal hangup, normal timeout, and caught faults attempt IDLE
  on every joint, even if one send fails. There is no automatic restart.
- Logs raw proposals, limited targets, observations, timings, state changes,
  calibration/checkpoint hashes, and the reported firmware watchdog settings.

## Test defaults (not hardware-certified safe values)

| Check | Default |
|---|---:|
| Policy interval | 20 ms (50 Hz) |
| Feedback maximum age | 100 ms |
| Maximum processing/control gap | 80 ms |
| Initialization interpolation | 5 seconds, plus rate-limited catch-up if needed |
| Initial target speed cap | 10 degrees/second |
| Policy blend | 5 seconds |
| Policy target speed cap | 20 degrees/second; at most 0.4 degrees per nominal cycle |
| Allowed initial position error before `r` | 8 degrees on every joint |
| Settled velocity before `r` | 5 degrees/second on every joint |
| Settled dwell | 1 second |
| Maximum outgoing target versus measured angle | 15 degrees |
| Maximum raw proposal versus last target | 60 degrees |
| Maximum measured joint speed | 120 degrees/second |
| Body tilt cutoff | 35 degrees from upright |
| Policy trial duration | 10 seconds, including the 5-second blend |
| Entire session timeout | 60 seconds |

Proposals outside the model limits are rejected, not silently clipped into a
mechanical boundary. A large proposal can be valid within the model yet still
be rejected by the additional jump/tracking rules. Do not simply increase a
threshold when a fault occurs; inspect its cause.

The hardware gains remain kp=20, kd=2, torque_limit=4, as in the previous hardware
controller; position/velocity integrator gains are set to zero with readback.
The torque limit is **not a 4 A supply-current limit**. The simulation config has
its own effort limits; this launcher does not increase hardware torque to match.

## Supported powered trial, only after the read-only checks pass

This code has not been tested on your physical robot. Keep a load-bearing support
attached, people clear of moving joints, and the physical power cutoff accessible.
Retain your existing 22 V / 4 A supply setting; the software cannot guarantee that
it stays within 4 A or prevent the supply from shutting down.

```bash
python guarded_standing/run_standing_guarded.py --enable-motors
```

- Startup sends IDLE and configures/reads back gains while torque is disabled.
- Press `i` once to begin the slow initial-pose move.
- Wait for `STATE=HOLD ready_for_r=True`. Review the printed measured/proposed table.
- `r` requests a timed policy trial. The initial proposal is checked before the
  first policy target is sent; the guard can stop the trial immediately.
- `q`, `x`, or Ctrl+C attempts torque disable and exits at any stage.
- After 10 seconds from `r` (including the blend), or 60 seconds total, the
  launcher **removes torque and exits**. The support must hold the robot.
- Unexpected motion or a current surge: use the hardware power cutoff.

## Limits of the protection

This does not demonstrate free-standing balance or certify mechanical limits.
A gradual/rate-limited controller is different from the original trained loop and
can perform worse. During policy operation, previous-action feedback is the
normalized *transmitted* target, not the discarded unrestricted policy proposal.
Its real-world behavior must be validated in supported tests; do not assume the
previous unguarded simulation result transfers unchanged.

No supply current/voltage feedback is measured. No firmware emergency stop is
implemented. Host receipt freshness cannot detect a sensor that sends new packets
containing frozen or wrong measurements. Complete computer hangs, SIGKILL, bus
failure, and power loss can prevent software IDLE commands from reaching motors.

The available firmware source initializes the watchdog timer at startup; changing
its register at runtime does not clearly reconfigure that timer. Consequently this
launcher **does not change or shorten the firmware watchdog**. It rejects a reported
zero or >1000 ms setting, but register readback does not prove that the watchdog is
compiled in or physically working. The stock watchdog may enter damping rather
than IDLE. Keep the independent power cutoff and support in place.

CAN locks prevent duplicate instances of this launcher, but cannot exclude unrelated
programs that do not use the same locks. Stop all other CAN/IMU applications.
Sensor-to-body mounting defaults to identity, matching your checked viewer. If you
used a mounting override in the viewer, pass the identical `--sensor-to-body W X Y Z`.

## Local verification

```bash
cd guarded_standing
python -m unittest -v test_guards
```

33 hardware-free tests cover numerical transition/rate limits, initial-pose gates,
feedback ages, packet decoding, timeouts, mid-batch failures, fault cleanup, action
history, and mocked complete launcher flows. No physical actuators were exercised.
