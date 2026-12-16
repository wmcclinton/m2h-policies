# Standing and short-step policies for our Berkeley Humanoid Lite

Two neural-network policies that make the robot stand and take short steps, the code that trained them, and what you need
to run them on the real robot.

![Legs with shoulder weights, and the hybrid](docs/img/robots.png)

> **Status, 2026-12-16: both policies work in simulation. Neither has run on the real robot yet.**
> Treat every powered run as an experiment: harness, clear space, power cutoff in reach.

| | Legs with weights | Hybrid |
|---|---|---|
| Robot | BHL v1.0 legs and trunk, a 5 lb plate on each shoulder, 15.9 kg | BHL v1.0 legs, BHL v1.5 torso and arms, 16.9 kg |
| Policy | [policies/legs_step](policies/legs_step) | [policies/hybrid_step](policies/hybrid_step) |
| Hip and knee torque limit | 4 Nm | 5 Nm |
| Ankle torque limit, all four motors | 3.5 Nm | 3.5 Nm |
| Falls in 300 simulated trials | 4 | 4 |
| Run it on the robot | `python run_short_step.py` | `python run_short_step.py --robot hybrid` |

**Picking this up from someone else? Start with [HANDOFF.md](HANDOFF.md).**

## I want to...

- **Run it on the robot tonight:** follow [docs/run-on-robot.md](docs/run-on-robot.md) from top to bottom.
- **Watch it first:** open the files in [videos/bhl](videos/bhl).
- **Understand what was done and why:** [docs/what-we-did.md](docs/what-we-did.md).
- **Know what is on the robot's computer:** [docs/robot-computer.md](docs/robot-computer.md).
- **Continue the work as an AI agent:** read [AGENTS.md](AGENTS.md) first.

## What's here

| Folder | Contents |
|---|---|
| `bhl/` | Training, testing, rehearsal and video code for these two robots |
| `policies/` | Final policies: `policy.onnx` runs on the robot, `checkpoint.pt` continues training, `tests.txt` has the results |
| `robot/package/` | Files to install on the robot computer. `robot/install.sh` does it |
| `robot/snapshot/` | Copy of the code that runs on the robot, taken 2026-12-16, with the lab's changes as patches |
| `videos/bhl/` | Simulation videos |
| `standwalk/`, `train.py`, `evaluate.py`, `checkpoints/`, notebooks | The earlier multi-robot project. See [docs/multi-robot-standwalk.md](docs/multi-robot-standwalk.md). Its policies assume stronger motors and will **not** run on this robot |

## Set up a computer

Testing and videos work on any Mac or Linux machine. Training needs an NVIDIA GPU.

```bash
python3 -m venv .venv && source .venv/bin/activate      # Python 3.12 was used
pip install -r requirements-bhl.txt                     # GPU machine: install the CUDA build of torch first
```

On James's PC this is already done in `~/standwalk/.venv`. Over SSH, put `MUJOCO_GL=egl` before commands that make videos.

## Test a policy in simulation

```bash
python bhl/suite.py policies/legs_step/policy.onnx                                  # 15 tests, 20 trials each
python bhl/suite.py policies/hybrid_step/policy.onnx --robot hybrid --torque 5
python bhl/evaluate.py --robot legs --policy policies/legs_step/policy.onnx --vx 0.15 --push 0.3
python bhl/film.py policies/legs_step/policy.onnx --robot legs                      # videos
python bhl/rehearse.py --robot legs --video rehearsal.mp4                           # the robot's own code, simulated motors
```

`rehearse.py` is the closest thing to the real robot. It runs the launcher and control code from the robot's computer,
and replaces only the CAN, IMU and gamepad connections. Run it after any change to a policy or launcher.

## Train

```bash
# continue from a finished policy (about 12 minutes for the legs and 30 for the hybrid on an RTX 5090)
python bhl/train.py --gpu --robot legs   --task step --resume policies/legs_step/checkpoint.pt   --out runs/bhl/legs_new   --envs 8192 --iterations 1500
python bhl/train.py --gpu --robot hybrid --task step --resume policies/hybrid_step/checkpoint.pt --out runs/bhl/hybrid_new --envs 8192 --iterations 3000 --torque 5
```

`--push 0.5` trains against harder pushes, `--reward ankle_effort=-0.2` changes a reward weight, and `--torque` / `--ankle`
set the motor limits. A new policy is written every 50 iterations. Pick one with `suite.py`, not by its training reward.

To put a new policy on the robot: copy its `.onnx` over the file in `robot/package/checkpoints/`, run `rehearse.py`, then
`robot/install.sh`.

## Licences

The robot models in `bhl/model/` and the code in `robot/snapshot/` come from the Berkeley Humanoid Lite project.
See [NOTICE.md](NOTICE.md).
