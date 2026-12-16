# Code on the robot computer

What is installed on the biped's onboard computer (`rmlab-MINI-S`), how the pieces fit together, and what to watch out for. Surveyed over SSH on 2026-12-16 by reading the code and logs. No motors were run, and the CAN adapters, IMU and gamepad were not connected at the time.

Unless stated otherwise, paths are relative to `~/Berkeley-Humanoid-Lite` on the robot. `lowlevel/` is short for `source/berkeley_humanoid_lite_lowlevel/`.

## Summary

- The robot runs a modified copy of UC Berkeley's **Berkeley Humanoid Lite**, legs only: 12 joints, no arms.
- A neural-network walking policy reads the IMU and joint encoders 25 or 50 times per second and sends target angles to 12 motor controllers over two CAN buses.
- The launcher in most recent use is `run_locomotion_gamepad.py` with the `policy_biped_4Nm` policy.
- Nothing starts at boot. There is no ROS, system service or cron job; every program is started by hand.

**Read these before powering the motors:**

1. **The robot-specific changes are not backed up.** The corrected motor IDs, calibration and custom launchers are uncommitted files on this computer. The lab's fork (`~/Humaniod`) does not contain them.
2. **Several scripts still use the wrong hip motor IDs or no longer start.** See [Known problems](#known-problems).
3. **Stop is the gamepad's X button or a stick click, not B.** Berkeley's README says B, but the code does not use it.
4. **Calibration must be rechecked after every motor power cycle.** The saved calibration is from 2026-10-30.

## The computer

| | |
|---|---|
| Hardware | Intel N95 mini PC, 8 GB RAM, 234 GB disk (12% used) |
| System | Ubuntu 22.04.5, kernel 6.8 |
| Python | 3.10.12, in `.venv` |
| Main packages | onnxruntime 1.23, torch 2.14 (CPU), mujoco 3.14, numpy 2.2, python-can 4.6, pyserial 3.5 |
| Not installed | Isaac Lab / Isaac Sim and rsl_rl (training), pink and pinocchio (arm teleoperation) |

Training therefore happens on another machine. This computer only runs finished policies and small simulations.

## Where the code is

| Location | Contents |
|---|---|
| `~/Berkeley-Humanoid-Lite` | **The working copy that runs the robot.** Berkeley's repository at `984741a`, plus local changes |
| ├ `lowlevel/` | Motor, IMU, gamepad and policy code (submodule, 7 files modified) |
| ├ `source/berkeley_humanoid_lite_assets/` | Robot models: URDF, MuJoCo, USD, meshes (submodule, 1 file modified) |
| ├ `source/berkeley_humanoid_lite/` | Isaac Lab training tasks and the MuJoCo simulator |
| ├ `guarded_standing/` | Separate launcher with strict safety checks (custom) |
| ├ `configs/`, `checkpoints/` | Policy settings and networks |
| └ `*.py` in the root | Custom launchers, calibration tools and viewers |
| `~/Humaniod` | Lab fork, `github.com/rmlresearch/Humaniod`. Adds one commit, `557485b`: the 4 Nm policy and its training code. Its submodule folders are empty, so it cannot run the robot as it stands |
| `~/Desktop/BHL-Code-Upload`, `~/Downloads` | Older or duplicate copies of the same scripts |
| `~/bhl_upstream_source.zip`, `~/bhl_transport_imu_changes.txt` | Berkeley's original low-level source, and a diff of the early CAN and IMU changes |

## Hardware mapping

Both buses run at 1 Mbit/s: the left leg on `can0`, the right leg on `can1`.

| Joint | Left ID | Left sign | Right ID | Right sign |
|---|---:|---:|---:|---:|
| Hip roll | **3** | −1 | **4** | −1 |
| Hip yaw | **1** | +1 | **2** | +1 |
| Hip pitch | 5 | −1 | 6 | +1 |
| Knee pitch | 7 | −1 | 8 | +1 |
| Ankle pitch | 11 | −1 | 12 | +1 |
| Ankle roll | 13 | +1 | 14 | **−1** |

Bold values differ from Berkeley's code: hip roll and yaw IDs are swapped on both legs, and right ankle roll is reversed.

- **Joint angle:** `sign × motor reading − offset`, in radians.
- **Motor controllers:** Berkeley's "Recoil" firmware. The one saved motor configuration shows version `0x20250226`, a 15:1 gearbox and a 1000 ms watchdog.
- **Gains:** kp 20, kd 2, torque limit 4 Nm. These are fixed in `Humanoid.enter_damping()`; the gains and limits in the policy YAML files are ignored on the real robot.
- **IMU:** HiWonder IM10A on `/dev/ttyUSB0` at 115200 baud. The code assumes it is aligned with the body; the project's own notes mark that as unverified.

## How it works

```text
gamepad ───────────────┐
IMU (USB serial) ──────┤
12 encoders (CAN) ─────┴─► 45 observations ─► policy (ONNX) ─► 12 target angles
        ▲                                                             │
        └───────────── motor controllers (position control) ◄─────────┘
```

| File in `lowlevel/berkeley_humanoid_lite_lowlevel/` | Role |
|---|---|
| `robot/humanoid.py` | The robot class: motor table, calibration, state machine, joint updates |
| `robot/imu.py` | Reads the IMU in a background thread |
| `recoil/core.py` | CAN protocol for the motor controllers |
| `policy/rl_controller.py` | Builds the observation, runs the network, scales its output |
| `policy/gamepad.py` | Reads the gamepad |
| `robot/bimanual.py` | Arm control; unused on this robot |

The 45 observations are velocity command (3), angular velocity (3), gravity direction (3), joint positions relative to the default pose (12), joint velocities (12) and the previous action (12). Each target angle is `0.25 × network output + default pose`.

The state machine has three states:

1. **Idle:** motors are damped; the robot does not hold itself up.
2. **Init:** joints move to a slightly crouched pose over 100 steps (4 s at 25 Hz, 2 s at 50 Hz).
3. **Running:** the policy controls the legs.

## Running the robot

Support the robot and keep the motor power cutoff within reach.

```bash
cd ~/Berkeley-Humanoid-Lite
source .venv/bin/activate

# 1. Bring up CAN
sudo ip link set can0 up type can bitrate 1000000
sudo ip link set can1 up type can bitrate 1000000

# 2. Check calibration. Save with S in each tool, then merge.
python tune_right_leg_offsets.py
python tune_left_leg_offsets.py
python update_standing_calibration.py

# 3. Check the gamepad and the policy. No motors are used.
python run_locomotion_gamepad.py --gamepad-test
python run_locomotion_gamepad.py --config configs/policy_biped_4Nm.yaml

# 4. Run with motors
python run_locomotion_gamepad.py --config configs/policy_biped_4Nm.yaml --enable-motors
```

| Control | Action |
|---|---|
| X or stick click | Stop. Also pressed once at startup to prove the gamepad works |
| A + LB | Move to the initial pose |
| A + RB | Start the policy, once the initial pose is reached |
| Left stick forward | Walk, up to 0.3 m/s |
| Keyboard `q`, `x` or Esc | Stop |

**After a stop, this launcher leaves the motors damped**, although its on-screen text says torque is removed.

Two useful options: `--auto-walk 0.3` stands, walks forward and stands again without the stick; `--viz-host 127.0.0.1` streams the robot's state to `view_robot_live.py`.

### Which launcher to use

| Launcher | Use | Protection |
|---|---|---|
| `run_locomotion_gamepad.py` | Walking with the gamepad; the current choice | Clamps targets to joint limits, caps speed at 0.3 m/s, stops on loop gaps over 80 ms or invalid IMU data |
| `guarded_standing/run_standing_guarded.py` | Standing tests, 50 Hz policies | Strictest: checks data age, tilt, joint speed and tracking error; 10 s policy limit; removes torque on exit |
| `guarded_standing/run_filtered_policy.py`, `…_25hz.py`, `run_filtered_hold.py` | As above, with a temporary velocity filter on the motors | Same as guarded |
| `run_walking_trial.py` | Short 0.05 m/s forward pulse from the keyboard | Same as guarded |
| `run_locomotion.py` (root and `lowlevel/scripts/`) | Berkeley's original loop | **Minimal:** no joint-limit clamp, full stick range (±1 m/s), no data checks |

The gamepad launcher does not detect a frozen IMU or a motor that stops replying; it keeps using the last value. The guarded launchers do detect missing or stale data.

## Calibration

The motors have a single encoder on the motor side, so the zero position can change after each power cycle.

1. `tune_left_leg_offsets.py` and `tune_right_leg_offsets.py` show the live leg in MuJoCo. Adjust each joint until the model matches the robot. Every save creates a new numbered file.
2. `update_standing_calibration.py` merges the newest file for each leg into `calibration_standing.yaml`, backing up the old one.
3. `humanoid.py` and the guarded launchers load that file and refuse to start if its motor mapping is wrong.

The file is in `lowlevel/scripts/motor/standing_preflight/standing_setup/`. The current version merges left file 13 and right file 18.

## Policies

All biped policies use the same 12 joints and 45 observations.

| Policy | Rate | Torque limit in config | Source |
|---|---:|---:|---|
| `policy_biped_4Nm` | 25 Hz | 4 Nm | Lab; matches the real robot's limit |
| `policy_biped_25hz_a` | 25 Hz | 6 Nm | Berkeley |
| `policy_biped_25hz_b` | 25 Hz | 5 Nm | Berkeley; starting point for the 4 Nm policy |
| `policy_biped_50hz` | 50 Hz | 5 Nm | Berkeley; default in most launchers |
| `policy_video` | 25 Hz | 7.5 Nm | Berkeley |
| `policy_humanoid`, `policy_humanoid_legs` | 25 Hz | 4 Nm arms, 6 Nm legs | Berkeley; need the 22-joint robot |

The lab trained the 4 Nm policy to tolerate 0–40 ms of command delay, pushes and varied friction. The fork's README reports no falls in 30 simulated trials, against falls at 6.3 s and 14.7 s for Berkeley's two 25 Hz policies. That is a simulation result and was not re-run for this survey. The policy does not follow pure sidestep or turn-in-place commands.

Training code is in `~/Humaniod`, task `Velocity-Berkeley-Humanoid-Lite-Biped-Robust-v0`. `scripts/sim2sim/eval_mujoco_headless.py` there runs the simulated trials.

## Diagnostic tools

| Script | Purpose | Commands motors? |
|---|---|---|
| `monitor_robot.py` | Streams joint angles and IMU to the viewer | No |
| `view_robot_live.py` | Live 3D view of the robot | No |
| `view_imu_pose.py` | Live IMU orientation | No |
| `sim_test_policy.py` | Tests a policy in MuJoCo with the real gains | No |
| `log_sim_standing.py` | Records a simulated standing run | No |
| `lowlevel/scripts/motor/check_can_assign.py` | Checks that the two CAN buses are not swapped | No |
| `lowlevel/scripts/motor/test_motor_heartbeat.py` | Lists which motor IDs answer | No |
| `lowlevel/scripts/motor/verify_imu.py` | IMU data rate, noise and checksum check; pass `--baud 115200` | No |
| `…/standing_setup/stand_preflight.py` | Shows what the policy would command; pass `--repo ~/Berkeley-Humanoid-Lite` | No |
| `lowlevel/scripts/motor/move_joints.py` | Moves one joint by keyboard | **Yes** |
| `lowlevel/scripts/motor/move_actuator.py` | Swings one motor by ±1 rad | **Yes** |

Run only one program that uses CAN or the IMU at a time. The motors' replies do not say which request they answer, so two programs can read each other's data.

## What the test logs show

`guarded_standing_logs/` holds 27 sessions from 2026-09-25 to 2026-10-27:

- **Holding the initial pose works.** 17 sessions entered position control and all 17 reached the hold state.
- **The 50 Hz policy never ran.** All 4 attempts were refused at once because it asked for a hip yaw angle beyond the joint limit.
- **The 25 Hz policy ran twice** with zero walking command: one full 10 s trial, and one stopped at 9.3 s when a knee target passed its limit by 0.08°. Body tilt stayed under 8°. The logs do not record whether the robot was supported.

The gamepad launcher writes no log, so there is no record on this computer of how the 4 Nm policy or the walking attempts went. The shell history shows it was started with motors enabled, including once with `--auto-walk 0.3`.

The 33 hardware-free tests for the guarded launcher pass.

## Known problems

### Could move the wrong joint or damage settings

| Problem | Effect |
|---|---|
| `move_joints.py` and `check_encoder.py` use Berkeley's hip IDs | Choosing "hip roll" moves or reads hip yaw, and the reverse |
| The C++ controller (`lowlevel/csrc`, `make run`) uses Berkeley's hip IDs and ankle sign | Wrong joints would be driven. Do not use it |
| `lowlevel/scripts/robot/write_configurations.py` writes settings to motor flash by joint name | The supplied backup file has Berkeley's values and IDs. Using it would store the wrong encoder offsets |
| `move_joints.py` says 2° per key press | The step is actually 5° |
| A fresh clone of the fork fetches Berkeley's original low-level code | It has none of this robot's ID, sign or calibration fixes |
| The fork's README suggests `run_locomotion.py` for the 4 Nm policy | That launcher does not clamp joint targets, and the policy is known to exceed joint limits briefly |

### Broken or misleading

| Problem | Effect |
|---|---|
| `run_locomotion_checked.py --enable-motors` and `inspect_initial_pose.py --enable-motors` expect an older `humanoid.py` | They crash at startup, before enabling motors. The offline check still works |
| `lowlevel/scripts/calibrate_joints.py` has the same mismatch | Crashes at startup |
| `calibrate_joints.py` in the root saves `calibration.yaml` | The current Python code never loads that file, so the calibration has no effect on the launchers |
| `lowlevel/scripts/test_imu.py` is for a different IMU | Shows nothing useful with the IM10A |
| `lowlevel/scripts/test_joystick.py` imports something that does not exist | Crashes. Use `--gamepad-test` instead |
| `start_can_transports.sh` brings up four CAN buses | Errors for `can2` and `can3`, which this robot does not use |
| The default config `configs/policy_biped.yaml` does not exist | Always pass `--config` to `run_locomotion.py` |
| The full-body MuJoCo model points to a missing mesh folder | Only the biped model was fixed, so 22-joint simulation should fail to load |

## Suggested next steps

1. **Back up the working copy.** Commit the changes in both submodules to lab-owned forks, and point `Humaniod` at them.
2. **Put the motor table in one place.** Have `move_joints.py` and `check_encoder.py` read IDs from `humanoid.py`.
3. **Add logging to `run_locomotion_gamepad.py`,** so walking tests leave a record.
4. **Add the guarded launcher's stale-data checks** to the gamepad launcher.
5. **Remove or archive** the broken scripts, the launcher backups and the old copies in `Desktop` and `Downloads`.
