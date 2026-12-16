#!/usr/bin/env python3
"""Test an ONNX leg policy in MuJoCo, the way the robot computer would run it.

Independent of the training code: 0.5 ms physics, explicit PD torques clipped to the motor limit, command latency,
sensor noise and pushes. Observations and targets match RlController on the robot (45 inputs, 12 leg targets).

    python bhl/evaluate.py --robot legs --policy P.onnx --vx 0.15 --trials 20
    python bhl/evaluate.py --policy ... --vx 0.3 --video walk.mp4
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
PARTS = ("hip_roll", "hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll")
LEGS = [f"leg_{s}_{p}_joint" for s in ("left", "right") for p in PARTS]
LEG_DEFAULT = np.array([0, 0, -.2, .4, -.3, 0] * 2)                 # configs/policy_biped_*.yaml on the robot
ARM_PARTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "wrist_yaw", "wrist_roll", "wrist_pitch")
ARMS = [f"{s}_{p}" for s in ("left", "right") for p in ARM_PARTS]
ARM_POSE = np.array([0, .15, 0, -.5, 0, 0, 0, 0, -.15, 0, -.5, 0, 0, 0])
KP, KD, ARM_KP, ARM_KD, ARM_TAU = 20., 2., 20., 1., 10.             # leg gains: Humanoid.enter_damping()
ACTION_SCALE, PHYSICS_DT = .25, .0005


def gravity_in_body(q):
    w, x, y, z = q
    return np.array([2*(w*y - x*z), -2*(y*z + w*x), -(1 - 2*(x*x + y*y))])


def run(policy, command, robot="legs", seconds=12., torque=4., ankle=None, latency_ms=20., push=0., noise=1., seed=0, rate=25., stand=2.,
        friction=1., payload=0., weights=1., reach=0., film=None, schedule=None):
    """One episode. Returns metrics; `film(model, data, t, command)` is called at every policy step."""
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_path(str(HERE/"model"/f"{robot}.xml")); d = mujoco.MjData(m)
    m.opt.timestep = PHYSICS_DT; m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    m.geom_friction[:, 0] = friction
    m.body_mass[m.body("base" if robot == "legs" else "torso").id] += payload
    for side in ("left", "right") if robot == "legs" else ():
        b = m.body(f"weight_{side}").id; m.body_mass[b] *= weights + 1e-9; m.body_inertia[b] *= weights + 1e-9
    mujoco.mj_setConst(m, d)
    limit = np.full(12, float(torque)); limit[[4, 5, 10, 11]] = torque if ankle is None else ankle
    armed = robot == "hybrid"
    options = ort.SessionOptions(); options.intra_op_num_threads = 1
    net = ort.InferenceSession(str(policy), options, providers=["CPUExecutionProvider"]); key = net.get_inputs()[0].name
    legs, arms = [m.joint(n).id for n in LEGS], [m.joint(n).id for n in ARMS if armed]
    lq, lv, aq, av = m.jnt_qposadr[legs], m.jnt_dofadr[legs], m.jnt_qposadr[arms], m.jnt_dofadr[arms]
    low, high = m.jnt_range[legs].T
    arm = ARM_POSE.copy()
    d.qpos[lq] = LEG_DEFAULT + rng.uniform(-.03, .03, 12); d.qpos[aq] = arm[:len(aq)]
    mujoco.mj_kinematics(m, d)
    feet = [m.geom("foot_left").id, m.geom("foot_right").id]
    def sole(g): return d.geom_xpos[g, 2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g]
    d.qpos[2] = -min(sole(g) for g in feet) + .002
    mujoco.mj_forward(m, d)
    h0 = d.subtree_com[1, 2]
    n_sub = round(1/rate/PHYSICS_DT); delay = round(latency_ms/1000/PHYSICS_DT)
    previous, target, queue = np.zeros(12), LEG_DEFAULT.copy(), []
    next_push = rng.uniform(3, 5)
    log = dict(vel=[], tilt=[], tau=[], sat=[], outside=0, steps=0, drift=[], contact=[], qd=[])
    fell = None; k = 0
    for step in range(int(seconds*rate)):
        t = step/rate
        cmd = np.array(schedule(t) if schedule else (command if t >= stand else (0, 0, 0)), float)
        q = d.sensor("quat").data.copy(); gyro = d.sensor("gyro").data.copy()
        obs = np.concatenate([cmd, gyro + noise*rng.normal(0, .05, 3), gravity_in_body(q) + noise*rng.normal(0, .015, 3),
                              d.qpos[lq] - LEG_DEFAULT + noise*rng.normal(0, .01, 12),
                              d.qvel[lv] + noise*rng.normal(0, .3, 12), previous]).astype(np.float32)
        previous = net.run(None, {key: obs[None]})[0][0].astype(float)
        wanted = previous*ACTION_SCALE + LEG_DEFAULT
        log["outside"] += bool(((wanted < low) | (wanted > high)).any()); log["steps"] += 1
        queue.append((k + delay, np.clip(wanted, low, high)))        # the gamepad launcher clamps to joint limits
        if reach:                                                    # swing both arms forward and back
            arm[[0, 7]] = -reach*(1 - np.cos(2*np.pi*t/4))/2
        if push and t >= next_push:
            d.qvel[:2] += push*np.array([np.cos(a := rng.uniform(0, 2*np.pi)), np.sin(a)]); next_push = t + rng.uniform(3, 5)
        for _ in range(n_sub):
            while queue and queue[0][0] <= k: target = queue.pop(0)[1]
            raw = KP*(target - d.qpos[lq]) - KD*d.qvel[lv]
            tau = np.clip(raw, -limit, limit)
            d.ctrl[:12] = tau
            if armed: d.ctrl[12:] = np.clip(ARM_KP*(arm - d.qpos[aq]) - ARM_KD*d.qvel[av], -ARM_TAU, ARM_TAU)
            mujoco.mj_step(m, d); k += 1
            log["tau"].append(tau); log["sat"].append(np.abs(raw) >= limit)
        if film: film(m, d, t, cmd)
        q = d.qpos[3:7]; tilt = np.degrees(np.arccos(np.clip(1 - 2*(q[1]**2 + q[2]**2), -1, 1)))
        log["tilt"].append(tilt)
        log["contact"].append([d.sensor("touch_left").data[0] > 1, d.sensor("touch_right").data[0] > 1])
        yaw = np.arctan2(2*(q[0]*q[3] + q[1]*q[2]), 1 - 2*(q[2]**2 + q[3]**2)); c, s = np.cos(yaw), np.sin(yaw)
        if t >= stand + 1: log["vel"].append([c*d.qvel[0] + s*d.qvel[1], -s*d.qvel[0] + c*d.qvel[1], d.sensor("gyro").data[2]])
        log["qd"].append(np.sqrt(np.mean(d.qvel[lv]**2)))
        if tilt > 45 or d.subtree_com[1, 2] < .6*h0:
            fell = t; break
    tau = np.array(log["tau"]); contact = np.array(log["contact"]); half = len(contact)//4
    lifts = int(((~contact[1:]) & contact[:-1])[half:].sum())
    return dict(fell=fell, seconds=log["steps"]/rate, max_tilt=float(max(log["tilt"])),
                velocity=np.mean(log["vel"], 0).tolist() if log["vel"] else [0, 0, 0],
                ankle_peak=float(np.abs(tau[:, [4, 5, 10, 11]]).max()), leg_peak=float(np.abs(tau[:, [0, 1, 2, 3, 6, 7, 8, 9]]).max()),
                ankle_rms=float(np.sqrt((tau[:, [4, 5, 10, 11]]**2).mean())), ankle_saturated=float(np.array(log["sat"])[:, [4, 5, 10, 11]].mean()),
                rms_torque=float(np.sqrt((tau**2).mean())), rms_by_joint=np.sqrt((tau**2).mean(0)).round(2).tolist(),
                saturated=float(np.mean(log["sat"])), outside=log["outside"]/log["steps"],
                steps_per_s=lifts/max((len(contact)-half)/rate, 1e-6), joint_speed=float(np.mean(log["qd"])),
                travel=float(np.hypot(*d.qpos[:2])))


def job(a): return run(a.pop("policy"), a.pop("command"), **a)


def batch(policy, command, trials=20, workers=6, **kw):
    with ProcessPoolExecutor(workers) as pool:
        rs = list(pool.map(job, [dict(policy=policy, command=command, seed=s, **kw) for s in range(trials)]))
    mean = lambda k: float(np.mean([r[k] for r in rs]))
    return dict(falls=sum(r["fell"] is not None for r in rs), trials=trials, seconds=mean("seconds"),
                max_tilt=max(r["max_tilt"] for r in rs), velocity=np.mean([r["velocity"] for r in rs], 0).round(3).tolist(),
                **{k: round(mean(k), 3) for k in ("ankle_peak", "leg_peak", "ankle_rms", "ankle_saturated", "rms_torque", "saturated", "outside", "steps_per_s", "joint_speed", "travel")})


def film_to(path, policy, size=(960, 720), **kw):
    import imageio.v2 as imageio
    state = {}; frames = []
    def film(m, d, t, cmd):
        if not state:
            state["r"] = mujoco.Renderer(m, size[1], size[0]); c = state["c"] = mujoco.MjvCamera()
            c.type = mujoco.mjtCamera.mjCAMERA_TRACKING; c.trackbodyid = m.body("base").id
            c.distance, c.azimuth, c.elevation = 2.1, 130, -12
        d.light_xpos[0, :2] = d.qpos[:2] + (1, -1)                  # keep the shadow light above the robot
        state["r"].update_scene(d, state["c"]); frames.append(state["r"].render().copy())
    result = run(policy, kw.pop("command", (0, 0, 0)), film=film, **kw)
    imageio.mimwrite(path, frames, fps=int(kw.get("rate", 25)), quality=8, macro_block_size=None)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", required=True); p.add_argument("--robot", choices=("legs", "hybrid"), default="legs")
    p.add_argument("--ankle", type=float, help="ankle torque limit [Nm]; default: same as --torque")
    for n, v in dict(vx=0., vy=0., wz=0., seconds=12., torque=4., latency_ms=20., push=0., noise=1., friction=1.,
                     payload=0., weights=1., reach=0.).items():
        p.add_argument("--" + n.replace("_", "-"), type=float, default=v)
    p.add_argument("--trials", type=int, default=20); p.add_argument("--video")
    a = vars(p.parse_args()); command = (a.pop("vx"), a.pop("vy"), a.pop("wz")); video = a.pop("video")
    if video:
        a.pop("trials"); print(json.dumps(film_to(video, a.pop("policy"), command=command, **a), indent=1))
    else:
        print(json.dumps(batch(a.pop("policy"), command, **a), indent=1))


if __name__ == "__main__":
    main()
