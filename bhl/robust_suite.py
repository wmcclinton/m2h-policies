#!/usr/bin/env python3
"""Test stand-and-walk policies against sensor drift, pushes and shoulder weights. CPU MuJoCo, independent of robust_env.py.

    python bhl/robust_suite.py A.onnx B.onnx --trials 20 --json out.json

The motors use the drifted encoders, as on the robot. Memory (policies with more than 45 inputs) is stacked like RlController:
oldest frame first, zeros at the start. Falls, stance and torque are reported per test; weights are per shoulder.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import mujoco
import numpy as np
import onnxruntime as ort

from evaluate import ACTION_SCALE, HERE, KD, KP, LEG_DEFAULT, LEGS, gravity_in_body

DT, SUB, LB = .001, 40, .45359237
REAL = dict(enc=2., drift=2., imu=2., gyro=.03, stale=.1)            # what we expect of the robot: degrees, degrees per run, ...
BAD = dict(enc=4., drift=3., imu=3., gyro=.04, stale=.15)
TESTS = {
    "stand": dict(), "stand, real sensors": REAL, "stand, bad sensors": BAD,
    "stand, push 0.4": dict(REAL, push=.4), "stand, push 0.6": dict(REAL, push=.6), "stand, push 0.8": dict(REAL, push=.8),
    "stand, shove 0.4": dict(REAL, shove=.4), "stand, shove 0.6": dict(REAL, shove=.6),
    "staggered start": dict(REAL, stagger=True),
    "walk 0.1": dict(REAL, vx=.1), "walk 0.2": dict(REAL, vx=.2), "walk 0.2, bad sensors": dict(BAD, vx=.2),
    "walk 0.15, push 0.4": dict(REAL, vx=.15, push=.4), "walk then stand": dict(REAL, vx=.2, until=8.),
    "back 0.1": dict(REAL, vx=-.1), "side 0.1": dict(REAL, vy=.1), "turn 0.3": dict(REAL, wz=.3)}
WEIGHTS = {"5+5": (5, 5), "10+10": (10, 10), "5+10": (5, 10)}


def run(policy, seed=0, load=(5, 5), seconds=16., hip=4., knee=4., ankle=3.5, vx=0., vy=0., wz=0., until=1e9, push=0., shove=0.,
        enc=0., drift=0., imu=0., gyro=0., stale=0., stagger=False, latency=None, friction=None, frames=None,
        enc_sd=.004, vel_sd=.4, gyro_sd=.05, tilt_sd=.01, gain=1., lag=0., spike=0., drop=0.):
    """Extra sensor trouble: gain of the gyro, lag of the tilt reading [s], spikes of up to 20 degrees (chance per joint reading), and
    dropouts of up to 0.3 s of the IMU or one leg's encoders (chance per reading of each)."""
    rng = np.random.default_rng(seed); m = mujoco.MjModel.from_xml_path(str(HERE/"model/legs.xml"))
    m.opt.timestep = DT; m.geom_friction[:, 0] = friction or rng.uniform(.6, 1.1)
    for s, lb in zip(("left", "right"), load):
        b = m.body(f"weight_{s}").id; k = max(lb, 1e-6)*LB/m.body_mass[b]; m.body_mass[b] *= k; m.body_inertia[b] *= k
    d = mujoco.MjData(m); mujoco.mj_setConst(m, d)
    limit = np.array([hip, hip, hip, knee, ankle, ankle]*2)
    o = ort.SessionOptions(); o.intra_op_num_threads = 1
    net = ort.InferenceSession(str(policy), o, providers=["CPUExecutionProvider"]); key = net.get_inputs()[0].name
    n_in = net.get_inputs()[0].shape[1]; memory = np.zeros(n_in, np.float32)
    j = [m.joint(n).id for n in LEGS]; lq, lv = m.jnt_qposadr[j], m.jnt_dofadr[j]; low, high = m.jnt_range[j].T
    q0 = LEG_DEFAULT + rng.uniform(-.03, .03, 12)
    if stagger:                                                      # one foot about 10 cm ahead of the other
        a = rng.choice([-1, 1])*.2; q0[2] += a; q0[4] -= a; q0[8] -= a; q0[10] += a
    d.qpos[lq] = q0; mujoco.mj_kinematics(m, d); feet = [m.geom("foot_left").id, m.geom("foot_right").id]
    d.qpos[2] = -min(d.geom_xpos[g, 2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g] for g in feet) + .002
    mujoco.mj_forward(m, d); h0 = d.subtree_com[1, 2]; mass = m.body_mass.sum(); base = m.body("base").id
    r = np.radians; bias = rng.uniform(-r(enc), r(enc), 12); rate = rng.uniform(-1, 1, 12)*r(drift)/seconds
    mount = rng.uniform(-r(imu), r(imu), 3); gb = rng.uniform(-gyro, gyro, 3)
    delay = round((rng.uniform(8, 32) if latency is None else latency)/1000/DT)
    odd = np.random.default_rng(seed + 10**6); low_pass, quiet, joints = None, np.zeros(3, int), None      # own random numbers: the older tests stay the same
    prev, target, reading = np.zeros(12), q0 + bias, None; old = target; next_push = rng.uniform(3, 4.5); force, f_end = np.zeros(3), -1.
    T, sat, tilt, vel, mid, gap, act, lifts, con0, fell = [], [], [], [], [], [], [], 0, None, None
    for i in range(int(seconds*25)):
        t = i/25; moving = 2 <= t < until; cmd = np.array([vx, vy, wz])*moving
        g, w = gravity_in_body(d.sensor("quat").data), d.sensor("gyro").data
        low_pass = g if low_pass is None or not lag else low_pass + (g - low_pass)*(1 - np.exp(-.04/lag)); g = low_pass
        new = np.r_[gain*(w + np.cross(mount, w)) + gb + rng.normal(0, gyro_sd, 3), g + np.cross(mount, g) + rng.normal(0, tilt_sd, 3)]
        quiet = np.where((quiet == 0) & (odd.random(3) < drop), odd.integers(1, 8, 3), np.maximum(quiet - 1, 0))
        if reading is None or (rng.random() >= stale and not quiet[0]): reading = new
        now = np.r_[d.qpos[lq] + bias - LEG_DEFAULT + rng.normal(0, enc_sd, 12), d.qvel[lv] + rng.normal(0, vel_sd, 12)]
        now[:12] += (odd.random(12) < spike)*odd.uniform(-.35, .35, 12)
        joints = now if joints is None else np.where(np.tile(np.repeat(quiet[1:] > 0, 6), 2), joints, now)
        frame = np.r_[cmd, reading, joints, prev]
        memory = np.r_[memory[45:], frame].astype(np.float32)
        a = net.run(None, {key: memory[None]})[0][0].astype(float); act.append(np.abs(a - prev).mean()); prev = a
        old, target = target, np.clip(a*ACTION_SCALE + LEG_DEFAULT, low, high)
        if (push or shove) and t >= next_push:
            ang = rng.uniform(0, 2*np.pi); u = np.array([np.cos(ang), np.sin(ang), 0])
            if push: d.qvel[:3] += push*u
            else: dur = rng.uniform(.15, .35); force, f_end = mass*shove/dur*u, t + dur
            next_push = t + rng.uniform(3, 4.5)
        d.xfrc_applied[base, :3] = force if t < f_end else 0
        for k in range(SUB):
            x = old if k < delay else target
            raw = KP*(x - d.qpos[lq] - bias) - KD*d.qvel[lv]; d.ctrl[:12] = np.clip(raw, -limit, limit)
            mujoco.mj_step(m, d)
            if k % 4 == 0: T.append(d.ctrl[:12].copy()); sat.append(np.abs(raw) >= limit)
        bias = bias + rate*.04
        if frames is not None: frames.append((t, d.qpos.copy(), cmd, force if t < f_end else 0*force))
        q = d.qpos[3:7]; tilt.append(np.degrees(np.arccos(np.clip(1 - 2*(q[1]**2 + q[2]**2), -1, 1))))
        yaw = np.arctan2(2*(q[0]*q[3] + q[1]*q[2]), 1 - 2*(q[2]**2 + q[3]**2)); c, s = np.cos(yaw), np.sin(yaw)
        turn = lambda v: np.array([c*v[0] + s*v[1], -s*v[0] + c*v[1]])
        L, R = d.geom_xpos[feet[0]], d.geom_xpos[feet[1]]; con = np.array([d.sensor("touch_left").data[0] > 1, d.sensor("touch_right").data[0] > 1])
        if con0 is not None: lifts += int((con0 & ~con).sum())
        con0 = con
        if moving and t >= 3: vel.append([*turn(d.qvel[:2]), d.sensor("gyro").data[2]])
        if (t > seconds - 3 if until < 1e9 or stagger else True) and not moving or not (vx or vy or wz):
            if t >= 2: mid.append(turn(d.subtree_com[1] - (L + R)/2)); gap.append(turn(L - R))
        if tilt[-1] > 45 or d.subtree_com[1, 2] < .6*h0: fell = t; break
    T = np.array(T); sat = np.array(sat); cm = lambda x, k: float(np.mean(np.abs(np.array(x)[:, k]))*100) if len(x) else float("nan")
    return dict(fell=fell is not None, tilt=max(tilt), vel=np.mean(vel, 0).tolist() if vel else [0, 0, 0], lifts=lifts/(len(tilt)/25),
                rms=np.sqrt((T**2).mean(0)).reshape(2, 6).tolist(), sat=sat.mean(0).reshape(2, 6).tolist(), jerk=float(np.mean(act)),
                stagger=cm(gap, 0), width=cm(gap, 1), side=cm(mid, 1))


def job(a): return run(**a)


def main():
    p = argparse.ArgumentParser(); p.add_argument("policies", nargs="+"); p.add_argument("--trials", type=int, default=8)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1)); p.add_argument("--json")
    p.add_argument("--hip", type=float, default=4.); p.add_argument("--knee", type=float, default=4.); p.add_argument("--ankle", type=float, default=3.5)
    p.add_argument("--tests", nargs="*", help="only tests whose name contains one of these"); p.add_argument("--weights", nargs="*", default=list(WEIGHTS))
    a = p.parse_args(); tests = {k: v for k, v in TESTS.items() if not a.tests or any(x in k for x in a.tests)}; out = {}
    lim = dict(hip=a.hip, knee=a.knee, ankle=a.ankle)
    plan = [(q, n, w, s) for q in a.policies for n in tests for w in a.weights for s in range(a.trials)]
    with ProcessPoolExecutor(a.workers) as ex:
        rs = list(ex.map(job, [dict(policy=q, seed=s, load=WEIGHTS[w], **lim, **tests[n]) for q, n, w, s in plan], chunksize=2))
    for q in a.policies:
        print(f"\n### {q}\n{'test':24s}" + "".join(f"{w:>8s}" for w in a.weights) + "    vx     vy     wz   steps/s tilt  stagger width  side cm | rms hip knee anklP anklR | at limit hip knee ankle")
        total = 0
        for n in tests:
            g = {w: [r for r, (q2, n2, w2, _) in zip(rs, plan) if (q2, n2, w2) == (q, n, w)] for w in a.weights}; al = sum(g.values(), [])
            falls = {w: sum(r["fell"] for r in x) for w, x in g.items()}; total += sum(falls.values())
            rms = np.sqrt((np.array([r["rms"] for r in al])**2).mean((0, 1))); sat = np.array([r["sat"] for r in al]).mean((0, 1)); v = np.mean([r["vel"] for r in al], 0)
            f = lambda k: np.nanmean([r[k] for r in al if not r["fell"]] or [np.nan])
            print(f"{n:24s}" + "".join(f"{falls[w]:5d}/{a.trials:<2d}" for w in a.weights) + f"  {v[0]:+.2f}  {v[1]:+.2f}  {v[2]:+.2f}   {f('lifts'):4.1f}   {f('tilt'):4.0f}   {f('stagger'):5.1f} {f('width'):5.1f} {f('side'):5.1f}    |"
                  f"  {rms[:3].max():.2f} {rms[3]:.2f} {rms[4]:.2f}  {rms[5]:.2f}  |  {sat[:3].max():4.0%} {sat[3]:4.0%} {sat[4:].max():4.0%}", flush=True)
            out.setdefault(q, {})[n] = dict(falls=falls, trials=a.trials, velocity=v.tolist(), rms=rms.tolist(), at_limit=sat.tolist(), **{k: float(f(k)) for k in ("lifts", "tilt", "stagger", "width", "side", "jerk")})
        print("total falls", total, "of", a.trials*len(tests)*len(a.weights))
    if a.json: json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
