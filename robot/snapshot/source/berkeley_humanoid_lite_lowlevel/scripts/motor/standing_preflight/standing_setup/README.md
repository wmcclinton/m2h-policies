# Standing-policy preflight — no motor actuation

This package uses the codebase available in the conversation workspace and the
four uploaded calibration/driver files. It does not need those files uploaded again.
It is a preparation and sensor-verification tool, NOT an active balancing controller.

## Run on the robot computer

Extract this folder inside `~/Berkeley-Humanoid-Lite`. Stop other programs that
read the IMU or use CAN. Keep the robot supported with the actuators idle.

```bash
cd ~/Berkeley-Humanoid-Lite
source .venv/bin/activate

# IMU only: first keep stationary for the full run.
python standing_setup/verify_imu.py --port /dev/ttyUSB0 --baud 460800 --seconds 20

# Offline checkpoint/config check: no hardware is opened.
python standing_setup/stand_preflight.py

# Actual sensor observations + proposed policy targets; no actuation.
python standing_setup/stand_preflight.py --live --seconds 20
```

The existing repository needs numpy, PyYAML, onnxruntime, python-can and pyserial.
If an import is missing, install the corresponding dependency in the active venv.
The checkpoint is expected at `checkpoints/policy_biped_50hz.onnx` in the repo.
Use `--repo /absolute/path/to/Berkeley-Humanoid-Lite` if extracted elsewhere.

There is no enable-motors flag in this package. Its CAN traffic consists only of
Recoil SDO reads of measured position (0x060) and measured velocity (0x054).
Serial IMU commands, motor targets, modes, gains and watchdog feeds are not sent.
Motor states are not changed, including on exit; begin with motors already idle.
Only one CAN parameter reader should run: this firmware's SDO replies do not echo
register addresses. The checker cannot distinguish replies to another program.

## Calibration and mapping

`calibration_standing.yaml` contains all 12 offsets from left_leg_calibration_1.yaml.
Its six right offsets exactly equal the uploaded right_leg_calibration_3.yaml.
No averaging or double application of offsets is performed. Only the stale
`left_offsets_origin` metadata was corrected; all 12 numeric values are unchanged.
The originals are preserved.

| Joint | Left CAN ID / sign | Right CAN ID / sign |
|---|---|---|
| Hip roll | 3 / -1 | 4 / -1 |
| Hip yaw | 1 / +1 | 2 / +1 |
| Hip pitch | 5 / -1 | 6 / +1 |
| Knee pitch | 7 / -1 | 8 / +1 |
| Ankle pitch | 11 / -1 | 12 / +1 |
| Ankle roll | 13 / +1 | 14 / -1 |

Left bus: can0. Right bus: can1. Order: six left joints, then six right joints.
Measured joint position is `sign * geared_position_rad - offset_rad`.
Measured velocity is `sign * geared_velocity_rad_s` (no offset subtraction).
The package reads these values and mappings from the calibration, not from the
outdated hardcoded assignments in the uploaded Humanoid implementation.

## Policy observations

The available runner is `source/berkeley_humanoid_lite_lowlevel/scripts/run_locomotion.py`.
The 50 Hz config/checkpoint pair has 45 observations, 12 actions, and no history.
Its checkpoint signature was inspected: `obs [1,45] -> actions [1,12]`, float32.

The config copy sets command_velocity to [0,0,0]. More importantly, the preflight
constructs each observation with zero commands directly; no joystick is imported.
The original RlController actually uses commands in the robot observation, so
changing only the original YAML is not sufficient to override a live gamepad.

Observation order matches RlController:
1. Zero forward/sideways/yaw-rate command (3)
2. Body angular velocity in rad/s (3)
3. Projected gravity in body coordinates (3)
4. Calibrated joint position minus policy default pose (12)
5. Joint velocity in rad/s (12)
6. Previous action = zero (12)

Previous action is held at zero for independent proposals: predicted targets are
not sent, so previous proposed outputs must not be presented as executed actions.
The configured trained action scale and default pose are preserved.
The printed targets are counterfactual proposals, not a closed-loop balance test.
A walking policy with zero commands may still step. Fixed joint angles are not
an active balancing controller either.

## IMU findings and physical check

The supplied imu.py is for the IM10A/WIT serial protocol. Its issues include:
- It reads but does not verify checksums.
- It can unpack incomplete serial reads and terminate the reader thread.
- It starts quaternion storage at [0,0,0,0] and has no packet-freshness guard.
- Its acceleration values are in g despite the m/s^2 annotation.
- Its angle annotation says yaw/pitch/roll; decoding is roll/pitch/yaw.
- stop() sets a flag but does not join the reader thread or close the serial port.

The supplied humanoid.py converts gyro deg/s to rad/s once, which is correct.
It directly forwards sensor axes with no mounting rotation. The diagnostic also
shows raw sensor-frame values. Preflight defaults to identity sensor-to-body
rotation, marked unverified; use --sensor-to-body W X Y Z only after establishing
how the sensor is mounted. It rotates gyro into body frame and composes the
orientation consistently. Merely zeroing displayed Euler angles is not a mounting fix.

First stationary run: inspect gyro mean/std, acceleration magnitude near 1 g,
quaternion norm near 1, per-stream rate/age, checksum failures and missing packets.
Then, in a separate run, slowly tilt the supported torso forward/back and left/right,
and turn about vertical. Record sensor-axis responses. Identity quaternion is not
required upright: yaw may be nonzero. If frames align, projected gravity upright
should be approximately [0,0,-1]. Host arrival times cannot measure true sensor
latency, and checksum-valid data do not prove correct axes.
The 0.2 s stale threshold is a diagnostic setting, not an approved control deadline.
SDO polling may be slower than the real controller's PDO loop; this is not a
real-time performance certification.

## Original controller blockers before actuation

The original uploaded humanoid.py is NOT modified by this package. It still has:
- Old hip roll/yaw IDs on both legs and wrong right ankle-roll sign relative to calibration.
- A fixed calibration.yaml filename rather than the combined file selected here.
- get_observations() dereferences command_controller even with use_gamepad=False.
- No healthy/fresh IMU startup gate and no mounting transform.
- Mode transitions that can enable position control; its standard launcher calls enter_damping().

Do not run the original walking launcher assuming this preflight fixed those files.
An active stand controller must incorporate the corrected mappings, combined offsets,
zero-command enforcement, healthy feedback gates, a checked initialization pose,
and a defined stop behavior. Actual IMU mounting and live joint feedback remain
necessary inputs before that controller is enabled.

## Verification completed here

- Exact right-offset equality across both uploaded calibration files.
- Syntax and imports of pure computation paths.
- Mapping/order/sign checks against both calibration metadata blocks.
- Observation layout and forced zero commands with a mocked inference session.
- Gyro unit conversion and consistent sensor-to-body quaternion/vector transforms.
- CAN requests limited to SDO reads, with target-register requests rejected.
- IMU decoder: fragmented input, checksum rejection/resynchronization, signed scales,
  invalid quaternion handling, known orientation/gravity calculations.
- ONNX checkpoint input/output shapes inspected from the local model file.

Full ONNX Runtime execution was not performed in this workspace because the runtime
was unavailable; use the offline command above in the robot's existing environment.
Live hardware, stability, mounting alignment and motor startup have not been tested.
