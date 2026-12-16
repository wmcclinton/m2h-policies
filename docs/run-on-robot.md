# Running the policies on the real robot

For whoever is standing next to the robot. Allow an hour the first time. Read it all before switching on motor power.

**These policies have only been run in simulation.** The first runs are there to find out what is different in reality.

## 1. Before you start

- [ ] **Harness** that can carry the whole robot (about 17 kg), attached to the trunk, with a way to lower it slowly.
- [ ] **Motor power cutoff** within reach of someone who does nothing else.
- [ ] Nobody inside the robot's reach. Two people: one on the cutoff and harness, one on the gamepad.
- [ ] Flat, hard, non-slippery floor, about 2 × 3 m clear.
- [ ] The robot matches the policy:

| `--robot` | What the robot must look like |
|---|---|
| `legs` | v1.0 legs and trunk, no arms. A **5 lb (2.27 kg) plate fixed firmly to each shoulder**, at the v1.0 shoulder joint, 13 cm either side of centre. They must not swing |
| `hybrid` | v1.0 legs with the v1.5 torso and arms. **Read section 6 first** |

Start with `legs`. It uses the torque limit this robot already runs at, and has fewer unknowns.

## 2. Connect and check

Plug in the two CAN adapters, the IMU and the gamepad. Then on the robot's computer (user `rmlab`), at its own screen or
over SSH (`ip addr show` on the robot gives its address):

```bash
cd ~/Berkeley-Humanoid-Lite
source .venv/bin/activate

ip -br link | grep can            # expect can0 and can1
ls /dev/ttyUSB0                   # the IMU
ls /dev/input/js0                 # the gamepad

python run_short_step.py          # offline check, opens no motor or sensor. Expect "CHECK PASSED"
```

If `run_short_step.py` is missing: `cd ~/standwalk && ./robot/install.sh`.

Switch on motor power **with the robot hanging in the harness**, then:

```bash
sudo ip link set can0 up type can bitrate 1000000
sudo ip link set can1 up type can bitrate 1000000

python source/berkeley_humanoid_lite_lowlevel/scripts/motor/check_can_assign.py     # expect "RESULT: CORRECT"
python run_locomotion_gamepad.py --gamepad-test     # press X: mode_switch must show 1. Ctrl+C to leave
```

**X is the stop button, or click either stick.** Berkeley's README says B; that is wrong.

## 3. Calibrate, every time motor power has been off

The motors forget their zero position. A wrong offset is the most likely reason for a fall.

```bash
python tune_right_leg_offsets.py      # adjust until the model matches the real leg, S saves, Q closes
python tune_left_leg_offsets.py
python update_standing_calibration.py # merges the newest file of each leg
```

Keys: `1`–`6` pick a joint, arrow up/down change its offset, `0` sets the joint to zero where it is now, `P` prints all.

Then look at the whole robot, still with no motor torque:

```bash
python view_robot_live.py        # terminal 1
python monitor_robot.py          # terminal 2; Ctrl+C when finished
```

- [ ] Move each joint by hand. The same joint on the model moves the same way.
- [ ] Tilt the trunk **forward**: the model tilts forward. Tilt it **left**: the model tilts left.

**If the model tilts the wrong way, stop.** The IMU is mounted differently from what the policy expects, and it will fall.
**Close `monitor_robot.py` before going on.** Only one program may use the motors at a time.

## 4. First powered run

```bash
python run_short_step.py --enable-motors
```

| Step | You do | You should see |
|---|---|---|
| 1 | Press and release **X** when asked | 12 lines ending in `confirmed`: 4 Nm for hips and knees, 3.5 Nm for ankles |
| 2 | Feet just above the floor. **A + LB** | Legs move to a slight crouch in 4 seconds. Compare with the video |
| 3 | Lower until the feet are flat, harness still carrying weight. **A + RB** | `Switching to RL running mode`. The robot holds itself |
| 4 | Slacken the harness slowly | It stands. Let it stand for 30 seconds |
| 5 | Left stick gently forward | Short quick steps, up to 0.2 m/s |
| 6 | Let go of the stick | It stops stepping and stands |
| 7 | Take the weight on the harness, then **X** | `Motors left in DAMPING` |

**Before stopping, always take the weight on the harness.** After a stop the motors only slow the joints down and the robot
sinks. This is also what happens if the program stops itself.

Stop straight away, with the power cutoff if needed, if you see shaking that grows, a joint moving the wrong way, a motor
getting hot or noisy, or a target-tracking error that keeps growing in the terminal.

After 30 seconds of walking commands, the launcher stops walking by itself and keeps standing. Restart it to walk again.

## 5. Afterwards

Every run is saved in `~/Berkeley-Humanoid-Lite/short_step_logs/`, 25 rows a second: IMU, joint angles, speeds, commands and
targets. **Keep these files.** They show how the real robot differs from the simulation, which is what the next round of
training needs. Write down what happened next to each file name.

## 6. The hybrid

The hybrid has more unknowns. Get `legs` working first.

- **Nothing in this repo moves the arms.** The policy controls the 12 leg motors only. The arms need their own controller
  that holds them still, at: shoulder roll 0.15 rad (9°) outward, elbow pitch −0.5 rad (29°), everything else 0.
- **Use separate CAN buses for the arms.** Berkeley gives arm and leg motors overlapping IDs, and `can0` and `can1` are the legs.
- **It uses 5 Nm on hips and knees**, more than this robot has used before. How long the printed gearboxes and motors can take
  that has not been measured. Keep runs short and feel the motors for heat.
- The adapter between pelvis and torso is not in the model, so the real weight and balance will differ.
- The simulation puts the IMU where it sits on the legs-only robot. If it moved, repeat the tilt check in section 3.

```bash
python run_short_step.py --robot hybrid                     # offline check
python run_short_step.py --robot hybrid --enable-motors
```

## 7. If something goes wrong

| Message or symptom | Cause and fix |
|---|---|
| `Cannot find device "can0"` | CAN adapter unplugged, or it needs replugging |
| `Device or resource busy` when bringing up CAN | It is already up. Carry on, or set it `down` first |
| `RESULT: SWAPPED` | The two CAN adapters are swapped. Swap the USB plugs |
| `... read back None; not enabling` | That motor does not answer: check its power and cable |
| `No valid IMU attitude received at startup` | IMU unplugged, or not on `/dev/ttyUSB0` |
| `Gamepad startup check timed out` | Press and release X within 15 seconds. Check with `--gamepad-test` |
| `Wait for initial pose to finish` | Wait for the crouch to finish, release the buttons, press A + RB again |
| `Control loop gap exceeded 80 ms` | Computer too busy, or motors replying late. Close other programs, check CAN wiring |
| `No PDO2 response from device N` | Motor N missed a reply. If it repeats, stop: the launcher keeps using old values |
| `CLAMPED: ...` | Normal. The policy asked for an angle past a joint's limit and it was cut back |
| Walks to one side | Expected: about 0.7 m over 2.7 m for the legs policy in rehearsal. The launcher cannot steer |
| Falls forward or backward when standing | Calibration first (ankle and hip pitch), then the IMU tilt check |
| Shakes | Loose weights or joints, or more delay than expected. Send the log |

**Do not use** `move_joints.py` or `check_encoder.py` (hip roll and yaw are mixed up), Berkeley's C++ controller, or
`scripts/robot/write_configurations.py` (would overwrite motor settings). Details are in [robot-computer.md](robot-computer.md).
