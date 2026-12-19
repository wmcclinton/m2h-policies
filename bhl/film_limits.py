#!/usr/bin/env python3
"""Find and film the limits of policies: one factor gets harder every 8 s, in the same run, until the robots fall.

    python bhl/film_limits.py --probe                          # only the numbers, 10 robots per policy
    python bhl/film_limits.py --out videos/limits              # 40 robots per policy, 12 of them shown (seeds 0 to 11, not picked)
    python bhl/film_limits.py --clips shoves NAME=policy.onnx,hip,knee,ankle ...

In every 8 s level the robot stands for 4 s and walks at 0.2 m/s for 4 s (clips with shoves: stands, two shoves per level).
CPU MuJoCo, independent of the training code. The last policy in the list is "the best one": the film stops soon after its last robot falls.
"""
import argparse
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from evaluate import ACTION_SCALE, HERE, KD, KP, LEG_DEFAULT, LEGS, gravity_in_body
from film_robust import ROOT, font

POLICIES = {"OLD legs_step": (ROOT/"legs_step/policy.onnx", 4, 4, 3.5), "NEW robust_memory": (ROOT/"robust_memory/policy.onnx", 4, 4, 3.5),
            "NEW robust_memory_hip5": (ROOT/"robust_memory_hip5/policy.onnx", 5, 4, 3.5)}
LB, HOLD, LEVELS, SHOWN, W, H = .45359237, 8., 14, 12, 640, 470
BASE = dict(left=5., right=5., enc=2., enc_noise=.25, imu=2., imu_noise=.6, shove=0.)
WHAT = dict(left="lb on the left shoulder", right="lb on the right shoulder", enc="deg encoder error", enc_noise="deg encoder noise", imu="deg IMU tilt error", imu_noise="deg IMU noise", shove="m/s shoves")
CLIPS = {   # name: (title, explanation, {factor: (first level, step)}, meter text, trained-up-to text)
    "1-weight-both": ("More and more weight on both shoulders", "The same weight on each side.", dict(left=(5, 2.5), right=(5, 2.5)), "{left:.1f} + {right:.1f} lb", "10.5 lb per side"),
    "2-weight-one-side": ("More and more weight on one shoulder", "The left side stays at 5 lb, the right side gets heavier.", dict(right=(5, 2.5)), "{left:.0f} lb left, {right:.1f} lb right", "10.5 lb on one side, 4.7 lb on the other"),
    "3-encoder-offset": ("Encoders drift further and further off", "Every joint has its own fixed error, up to the angle shown. The motors act on the wrong angle too.", dict(enc=(2, 2)), "every joint off by up to {enc:.1f} deg", "about 7 deg"),
    "4-encoder-noise": ("Encoders get noisier", "Random jitter on every joint reading, new 25 times a second. The number is its standard deviation.", dict(enc_noise=(.25, 1.)), "jitter of {enc_noise:.2f} deg", "0.34 deg"),
    "5-imu-tilt": ("The IMU is mounted more and more crooked", "Tilted by up to the angle shown about each axis. The gyro also drifts: 0.6 deg/s for every degree.", dict(imu=(2, 2.5)), "IMU off by up to {imu:.1f} deg", "about 5 deg"),
    "6-imu-noise": ("The IMU gets noisier", "Random jitter on the tilt reading (standard deviation shown), and 5 deg/s of gyro jitter for every degree.", dict(imu_noise=(.6, 1.5)), "jitter of {imu_noise:.1f} deg", "1.1 deg"),
    "7-shoves": ("Shoved harder and harder", "Two shoves per level from random directions, at shoulder height, 0.25 s long. The robot stands.", dict(shove=(.1, .05)), "{shove:.2f} m/s  =  {N:.0f} N for 0.25 s", "a level that adapts to each robot, 0.3 m/s on average"),
    "8-everything": ("Everything gets harder at once", "All factors rise together. The robot stands and is shoved twice per level.",
        dict(left=(5, .5), right=(5, 1.25), enc=(1, .75), enc_noise=(.25, .15), imu=(1, .6), imu_noise=(.6, .3), shove=(.05, .035)),
        "{left:.1f}+{right:.1f} lb | encoders {enc:.1f} deg, jitter {enc_noise:.1f} | IMU {imu:.1f} deg, jitter {imu_noise:.1f} | shove {shove:.2f} m/s", "each factor on its own as in the other videos")}


def levels(clip, k):
    v = dict(BASE); v.update({f: a + b*k for f, (a, b) in CLIPS[clip][2].items()}); return v


def robot_mass(v): m = mujoco.MjModel.from_xml_path(str(HERE/"model/legs.xml")); return m.body_mass.sum() - sum(m.body(f"weight_{s}").mass[0] for s in ("left", "right")) + (v["left"] + v["right"])*LB


def meter(clip, k, kg=None): v = levels(clip, k); return CLIPS[clip][3].format(**v, N=robot_mass(v)*v["shove"]/.25)


def run(a):
    """One robot through all levels. Returns the fall time (None: never) and, if asked, 25 frames per second."""
    clip, policy, hip, knee, ankle, seed, keep = a; rng = np.random.default_rng(seed); m = mujoco.MjModel.from_xml_path(str(HERE/"model/legs.xml")); m.opt.timestep = .001
    m.geom_friction[:, 0] = rng.uniform(.6, 1.1); d, scratch = mujoco.MjData(m), mujoco.MjData(m); bodies = {s: m.body(f"weight_{s}").id for s in ("left", "right")}
    unit = {s: (m.body_mass[b], m.body_inertia[b].copy()) for s, b in bodies.items()}; held = {}
    def load(v):
        if all(abs(held.get(s, -1) - v[s]) < 1e-6 for s in bodies): return
        for s, b in bodies.items(): k = v[s]*LB/unit[s][0]; m.body_mass[b] = unit[s][0]*k; m.body_inertia[b] = unit[s][1]*k; held[s] = v[s]
        mujoco.mj_setConst(m, scratch)
    load(levels(clip, 0)); limit = np.array([hip, hip, hip, knee, ankle, ankle]*2, float); o = ort.SessionOptions(); o.intra_op_num_threads = 1
    net = ort.InferenceSession(str(policy), o, providers=["CPUExecutionProvider"]); key = net.get_inputs()[0].name; memory = np.zeros(net.get_inputs()[0].shape[1], np.float32)
    j = [m.joint(n).id for n in LEGS]; lq, lv = m.jnt_qposadr[j], m.jnt_dofadr[j]; low, high = m.jnt_range[j].T
    d.qpos[lq] = q0 = LEG_DEFAULT + rng.uniform(-.03, .03, 12); mujoco.mj_kinematics(m, d); feet = [m.geom(f"foot_{s}").id for s in bodies]
    d.qpos[2] = -min(d.geom_xpos[g, 2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g] for g in feet) + .002
    mujoco.mj_forward(m, d); h0 = d.subtree_com[1, 2]; base = m.body("base").id; r = np.radians
    u_enc, u_imu, u_gyro = rng.uniform(-1, 1, 12), rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3); delay = round(rng.uniform(8, 32)); steps = int(HOLD*25)
    prev, reading, frames = np.zeros(12), None, []; target = old = q0 + u_enc*r(levels(clip, 0)["enc"]); force, left = np.zeros(3), 0; shoves = "shove" in CLIPS[clip][2]
    for i in range(LEVELS*steps):
        k, s = divmod(i, steps); now, before = levels(clip, k), levels(clip, max(k - 1, 0)); x = min(1., s/25); v = {f: before[f] + (now[f] - before[f])*x for f in now}    # each change takes 1 s
        load(v); bias, mount, gb = u_enc*r(v["enc"]), u_imu*r(v["imu"]), u_gyro*r(.6*v["imu"]); walking = not shoves and s >= steps//2; cmd = np.array([.2*walking, 0, 0])
        g, w = gravity_in_body(d.sensor("quat").data), d.sensor("gyro").data; sd = r(v["imu_noise"])
        new = np.r_[w + np.cross(mount, w) + gb + rng.normal(0, 5*sd, 3), g + np.cross(mount, g) + rng.normal(0, sd, 3)]
        if reading is None or rng.random() >= .1: reading = new
        memory = np.r_[memory[45:], cmd, reading, d.qpos[lq] + bias - LEG_DEFAULT + rng.normal(0, r(v["enc_noise"]), 12), d.qvel[lv] + rng.normal(0, .4, 12), prev].astype(np.float32)
        prev = net.run(None, {key: memory[None]})[0][0].astype(float); old, target = target, np.clip(prev*ACTION_SCALE + LEG_DEFAULT, low, high)
        if shoves and s in (steps//4, 3*steps//4): a = rng.uniform(0, 2*np.pi); force, left = m.body_mass.sum()*v["shove"]/.24*np.array([np.cos(a), np.sin(a), 0]), 6
        d.xfrc_applied[base, :3] = force if left > 0 else 0; pushed = force if left > 0 else 0*force; left -= 1
        for n in range(40): d.ctrl[:12] = np.clip(KP*((old if n < delay else target) - d.qpos[lq] - bias) - KD*d.qvel[lv], -limit, limit); mujoco.mj_step(m, d)
        if keep: frames.append((d.qpos.copy(), pushed))
        q = d.qpos[3:7]
        if 1 - 2*(q[1]**2 + q[2]**2) < np.cos(np.radians(45)) or d.subtree_com[1, 2] < .6*h0: return i/25, frames
    return None, frames


def panel(a):
    name, sims, falls, seconds, file = a; m = mujoco.MjModel.from_xml_path(str(HERE/"model/legs.xml")); d = mujoco.MjData(m); r = mujoco.Renderer(m, H, W, max_geom=20000)
    cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 4.9, 140, -19; opt, pert, base, move = mujoco.MjvOption(), mujoco.MjvPerturb(), m.body("base").id, mujoco.mjtCatBit.mjCAT_DYNAMIC
    spot = [np.array([1.1*(k//4 - 1), 1.1*(k % 4 - 1.5)]) for k in range(len(sims))]; look = np.zeros(2)
    with imageio.get_writer(file, fps=25, quality=9, macro_block_size=None) as out:
        for i in range(int(seconds*25)):
            now = [f[min(i, len(f) - 1)] for _, f in sims]; up = [fell is None or i/25 < fell for fell, _ in sims]
            if any(up): look += .08*(np.mean([q[:2] for (q, _), u in zip(now, up) if u], 0) - look)
            cam.lookat[:] = *look, .35
            for k, ((q, force), ok) in enumerate(zip(now, up)):
                d.qpos[:] = q; d.qpos[:2] += spot[k]; mujoco.mj_forward(m, d); d.light_xpos[0, :2] = look + (1, -1); n0 = 0
                if k == 0: r.update_scene(d, cam)
                else: n0 = r.scene.ngeom; mujoco.mjv_addGeoms(m, d, opt, pert, move, r.scene)
                for g in range(n0, r.scene.ngeom):
                    if not ok and r.scene.geoms[g].category == move: r.scene.geoms[g].rgba[:3] = (.85, .1, .1)
                if ok and np.linalg.norm(force) > 1:
                    g = r.scene.geoms[r.scene.ngeom]; tip = d.xpos[base] + (0, 0, .12); u = force/np.linalg.norm(force)
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([1, .85, 0, 1], np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, .03, tip - .55*u, tip - .1*u); r.scene.ngeom += 1
            n = sum(f is None or i/25 < f for f in falls); im = Image.fromarray(r.render()); p = ImageDraw.Draw(im); p.rectangle((0, 0, W, 64), fill=(20, 20, 24))
            p.text((12, 6), name, font=font(23), fill=(255, 190, 90) if name.startswith("OLD") else (150, 220, 255)); p.text((12, 37), f"still up: {n} of {len(falls)} robots", font=font(19), fill="white")
            p.rectangle((W - 252, 24, W - 12, 42), fill=(70, 30, 30)); p.rectangle((W - 252, 24, W - 252 + 240*n/len(falls), 42), fill=(80, 200, 110)); out.append_data(np.asarray(im))
    r.close(); return file


def survivors(falls, k): return sum(f is None or f >= (k + 1)*HOLD for f in falls)


def broke(falls, k_max=LEVELS):
    """First level that fewer than 90%, and fewer than half, of the robots got through."""
    return [next((k for k in range(k_max) if survivors(falls, k) < x*len(falls)), None) for x in (.9, .5)]


def chart(clip, P, F, size):
    im = Image.new("RGB", size, (18, 20, 28)); p = ImageDraw.Draw(im); p.text((60, 36), "Result: " + CLIPS[clip][0].lower(), font=font(40), fill="white"); x0, y0, w, h = 130, 130, size[0] - 260, 330
    colors = [(255, 180, 80), (110, 200, 255), (130, 240, 150)]; n = len(next(iter(F.values()))); last = min(LEVELS, max((max((int(f//HOLD) for f in v if f is not None), default=0) for v in F.values())) + 2)
    for y in (0, .5, 1): p.line((x0, y0 + h*(1 - y), x0 + w, y0 + h*(1 - y)), fill=(70, 75, 90)); p.text((x0 - 80, y0 + h*(1 - y) - 14), f"{y:.0%}", font=font(22), fill=(200, 205, 215))
    for k in range(last):
        t = meter(clip, k) if clip != "8-everything" else f"level {k+1}"; t = t.replace("every joint off by up to ", "").replace("IMU off by up to ", "").replace("jitter of ", "").replace("5 lb left, ", "").split("  =")[0]
        X = x0 + w*(k + .5)/last; p.text((X, y0 + h + (12 if k % 2 == 0 else 38)), t, font=font(17), fill=(200, 205, 215), anchor="ma")
    for (name, falls), c in zip(F.items(), colors):
        pts = [(x0 + w*(k + .5)/last, y0 + h*(1 - survivors(falls, k)/n)) for k in range(last)]; p.line(pts, fill=c, width=5); [p.ellipse((x-7, y-7, x+7, y+7), fill=c) for x, y in pts]
    y = y0 + h + 90; p.text((60, y), "Share of robots that got through each level. Level at which each policy broke:", font=font(24), fill=(215, 220, 230)); y += 44
    for (name, falls), c in zip(F.items(), colors):
        a, b = broke(falls); say = lambda k: "never in this test" if k is None else meter(clip, k) if clip != "8-everything" else f"level {k+1} ({meter(clip, k)})"
        p.text((60, y), f"{name}:", font=font(24), fill=c); p.text((420, y), f"first falls (over 10%): {say(a)}", font=font(20), fill="white"); p.text((420, y + 28), f"most fall (over 50%): {say(b)}", font=font(20), fill="white"); y += 66
    return np.asarray(im)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("policies", nargs="*", help="NAME=file.onnx,hip,knee,ankle")
    p.add_argument("--clips", nargs="*", default=[""]); p.add_argument("--out", type=Path, default=Path("videos/limits")); p.add_argument("--workers", type=int, default=5)
    p.add_argument("--trials", type=int, default=40); p.add_argument("--probe", action="store_true"); a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True); n = 10 if a.probe else a.trials; table = {}
    P = {k: (v.split(",")[0], *map(float, v.split(",")[1:])) for k, v in (x.split("=", 1) for x in a.policies)} or POLICIES; width = W*len(P)
    for clip in [c for c in CLIPS if any(x in c for x in a.clips)]:
        title, text, _, _, trained = CLIPS[clip]
        with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(a.workers) as ex:
            R = list(ex.map(run, [(clip, str(f), h, k, z, s, s < SHOWN and not a.probe) for f, h, k, z in P.values() for s in range(n)])); R = {name: R[i*n:(i + 1)*n] for i, name in enumerate(P)}; F = {k: [f for f, _ in v] for k, v in R.items()}; table[clip] = F
            for name, falls in F.items(): print(f"{clip:20s}{name:26s} still up after each level:", *(survivors(falls, k) for k in range(LEVELS)), "| 10% down, half down at:", *("-" if k is None else meter(clip, k) if clip != "8-everything" else f"level {k+1}" for k in broke(falls)), sep="  ", flush=True)
            if not a.probe:
                best = F[list(P)[-1]]; end = LEVELS*HOLD if None in best else min(LEVELS*HOLD, max(best) + 3); top = 112; size = (width, top + H)
                files = list(ex.map(panel, [(name, v[:SHOWN], F[name], end, f"{tmp}/{i}.mp4") for i, (name, v) in enumerate(R.items())])); card = Image.new("RGB", (width, top + H), (18, 20, 28)); q = ImageDraw.Draw(card); q.text((60, 50), title, font=font(46), fill="white"); y = 140
                for x in (text, f"It gets harder every {HOLD:.0f} s. " + ("" if "shove" in CLIPS[clip][2] else "In each level the robot stands for 4 s, then walks at 0.2 m/s for 4 s."), "Trained up to: " + trained + ".",
                          "Unless shown: 5 + 5 lb, encoders off by up to 2 deg, IMU off by up to 2 deg, small noise, 10% repeated IMU readings, 8 to 32 ms delay.", "" if "shove" in CLIPS[clip][2] else "Known problem: while walking, these policies rest on the ankle end stops, so real walking will be harder.",
                          "SIMULATION. Hip / knee / ankle limits: " + ", ".join(f"{k} {h:g}/{g:g}/{z:g}" for k, (_, h, g, z) in P.items()) + " Nm."): q.text((60, y), x, font=font(25), fill=(255, 200, 120) if x.startswith("Known") else (215, 220, 230)); y += 54
                big = np.asarray(Image.fromarray(chart(clip, P, F, (width, 820))).resize((int(width*(top + H)/820), top + H))); pad = (width - big.shape[1])//2; final = np.full((top + H, width, 3), (18, 20, 28), np.uint8); final[:, pad:pad + big.shape[1]] = big
                with imageio.get_writer(a.out/f"{clip}.mp4", fps=25, macro_block_size=None, codec="libx264", output_params=["-crf", "26", "-preset", "medium", "-movflags", "+faststart"]) as out:
                    for _ in range(8*25): out.append_data(np.asarray(card))
                    for i, now in enumerate(zip(*[imageio.get_reader(f) for f in files])):
                        k = min(int(i/25//HOLD), LEVELS - 1); bar = Image.new("RGB", (width, top), (240, 240, 240)); q = ImageDraw.Draw(bar); walking = "shove" not in CLIPS[clip][2] and i/25 % HOLD >= HOLD/2
                        q.text((14, 10), title, font=font(26), fill="black"); q.text((width - 16, 12), f"SIMULATION  {i/25:5.1f} s  " + ("WALKING" if walking else "standing"), font=font(22), fill=(170, 60, 0) if walking else (40, 40, 40), anchor="ra")
                        q.rectangle((0, 50, width, top), fill=(60, 66, 80)); q.rectangle((0, 50, width*(k + 1)/LEVELS, top), fill=(150, 60, 40)); q.text((14, 64), f"Level {k+1}:  {meter(clip, k)}", font=font(28 if clip != "8-everything" else 26), fill="white"); out.append_data(np.vstack([np.asarray(bar), np.hstack(now)]))
                    for _ in range(9*25): out.append_data(final)
                Image.fromarray(final).save(a.out/f"{clip}.png"); print("wrote", a.out/f"{clip}.mp4", flush=True)
        (a.out/"limits.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
