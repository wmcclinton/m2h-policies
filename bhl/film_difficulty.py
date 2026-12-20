#!/usr/bin/env python3
"""Longer videos that answer one question each: one row per policy, one column per difficulty, 6 robots in each panel for 30 s.

    python bhl/film_difficulty.py --out videos/difficulty                # all five clips
    python bhl/film_difficulty.py --clips weights --out X OLD=a.onnx,4,4,3.5 NEW=b.onnx,5,5,3.5

Each clip opens with a card that lists the conditions. Robots are seeds 0 to 5, not picked; every row gets the same ones. A robot that falls
turns red and stays there. Yellow arrows are shoves. Shoulder weights: blue 5 lb, orange 10 lb, none if absent.
"""
import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from evaluate import HERE
from film_robust import ROOT, font, trial

POLICIES = {"OLD legs_step": (ROOT/"legs_step/policy.onnx", 4, 4, 3.5), "NEW robust_memory": (ROOT/"robust_memory/policy.onnx", 4, 4, 3.5),
            "NEW robust_memory_hip5": (ROOT/"robust_memory_hip5/policy.onnx", 5, 4, 3.5)}
WALK = dict(vx=.2, until=12.); USUAL = dict(enc=2., drift=2., imu=2., gyro=.03, stale=.1)
sensors = lambda enc=2, drift=2, imu=2, gyro=.03: dict(enc=enc, drift=drift, imu=imu, gyro=gyro, stale=.1)
STOPS = "Known problem: legs_step and robust_memory walk on their ankle end stops. Round 2 and 3 do not."
ALWAYS = "Always on: random noise on every reading, 10% repeated IMU readings, 8 to 32 ms delay, random floor friction."
CLIPS = {      # name: (question, card text, walks?, [(column title, conditions)])
    "1-weights": ("How much shoulder weight can it carry, and can it be uneven?",
        ["Blue plate = 5 lb, orange plate = 10 lb. The new policies were trained with 4.7 to 10.5 lb on each side.", "No shoves. Encoders off by up to 2 deg (plus up to 2 deg of drift), IMU tilted by up to 2 deg.", ALWAYS, STOPS], True,
        [(t, dict(USUAL, **WALK, load=l)) for t, l in (("5 lb + 5 lb", (5, 5)), ("10 lb + 10 lb", (10, 10)), ("5 lb left + 10 lb right", (5, 10)), ("0 + 10 lb (never trained)", (0, 10)))]),
    "2-encoder-error": ("How wrong can the joint encoders be?",
        ["Every joint gets its own error, up to the angle shown, and drifts by up to half as much again during the 30 s.", "The motors act on the wrong angle too, as on the robot. 5 lb per shoulder, IMU tilted by up to 2 deg, no shoves.", "Trained with up to 4 deg at the start and 7 deg at most.", ALWAYS, STOPS], True,
        [(t, dict(sensors(enc=e, drift=e/2), **WALK, load=(5, 5))) for t, e in (("no encoder error", 0), ("up to 3 deg", 3), ("up to 6 deg", 6), ("up to 9 deg", 9))]),
    "3-imu-error": ("How wrong can the IMU be?",
        ["The IMU is tilted by up to the angle shown, in a random direction, and its gyro reads up to the speed shown when still.", "5 lb per shoulder, encoders off by up to 2 deg plus 2 deg of drift, no shoves. Trained with up to 3 deg of tilt, slowly wandering by 2 more.", ALWAYS, STOPS], True,
        [(t, dict(sensors(imu=i, gyro=g), **WALK, load=(5, 5))) for t, i, g in (("perfect mounting", 0, 0), ("3 deg, 1.7 deg/s", 3, .03), ("6 deg, 3.4 deg/s", 6, .06), ("9 deg, 5.2 deg/s", 9, .09))]),
    "4-shoves": ("How hard can it be shoved while standing?",
        ["A shove at shoulder height from a random direction every 3 to 4.5 s, about 7 in 30 s. Each lasts 0.15 to 0.35 s.", "The speed is how fast it would move the whole robot if nothing resisted. {forces}", "5 lb per shoulder, encoders off by up to 2 deg plus 2 deg of drift, IMU tilted by up to 2 deg.", ALWAYS], False,
        [(t, dict(USUAL, load=(5, 5), shove=s)) for t, s in (("0.2 m/s", .2), ("0.3 m/s", .3), ("0.4 m/s", .4), ("0.5 m/s", .5))]),
    "5-everything-at-once": ("What if all of it happens at once?",
        ["MILD:  5 + 5 lb, encoders 2 deg + 1 deg drift, IMU 1 deg, shoves 0.1 m/s", "EXPECTED:  5 + 10 lb, encoders 2 deg + 2 deg drift, IMU 2 deg, shoves 0.2 m/s",
         "HARD:  5 + 10 lb, encoders 4 deg + 3 deg drift, IMU 3 deg, shoves 0.3 m/s", "EXTREME:  10 + 10 lb, encoders 6 deg + 3 deg drift, IMU 5 deg, shoves 0.4 m/s", ALWAYS, STOPS], True,
        [("MILD", dict(sensors(2, 1, 1, .02), **WALK, load=(5, 5), shove=.1)), ("EXPECTED", dict(sensors(2, 2, 2, .03), **WALK, load=(5, 10), shove=.2)),
         ("HARD", dict(sensors(4, 3, 3, .04), **WALK, load=(5, 10), shove=.3)), ("EXTREME", dict(sensors(6, 3, 5, .05), **WALK, load=(10, 10), shove=.4))]),
    "6-noisy-sensors": ("What if the sensor readings are much noisier than on the robot?",
        ["Random error on every reading, 25 times a second. The robot's own logs show under about 0.1 deg on the encoders.", "JOINT SPEED: 2 rad/s.   GYRO: 25 deg/s.   5 lb per shoulder, no shoves.",
         "ALL AT ONCE: encoders 1.5 deg, joint speed 1 rad/s, tilt 1.5 deg, gyro 10 deg/s and 20% too fast, tilt 0.04 s late,", "spikes up to 20 deg, dropouts up to 0.3 s, encoders and IMU also off by up to 4 deg.", STOPS], True,
        [(t, dict(USUAL, **WALK, load=(5, 5)) | x) for t, x in (("as on the robot", dict(gain=1.2, spike=.001)), ("joint speed jitter", dict(vel_sd=2.)), ("gyro jitter", dict(gyro_sd=np.radians(25))),
            ("all at once", dict(enc=4., imu=4., enc_sd=np.radians(1.5), vel_sd=1., tilt_sd=np.radians(1.5), gyro_sd=np.radians(10), lag=.04, gain=1.2, spike=.003, drop=.003)))])}
SHOWN, TRIALS, SECONDS, CARD, W, H = 6, 30, 30., 7, 480, 320


def mass(load): m = mujoco.MjModel.from_xml_path(str(HERE/"model/legs.xml")); return m.body_mass.sum() - sum(m.body(f"weight_{s}").mass[0] for s in ("left", "right")) + sum(load)*.45359237


def panel(a):
    name, sims, falls, load, file = a; m = mujoco.MjModel.from_xml_path(str(HERE/"model/legs.xml")); d = mujoco.MjData(m)
    for s, lb in zip(("left", "right"), load):
        for g in np.flatnonzero(m.geom_bodyid == m.body(f"weight_{s}").id): m.geom_matid[g] = -1; m.geom_rgba[g] = (.15, .4, .95, 1) if lb == 5 else (1, .5, .05, 1) if lb else (0, 0, 0, 0)
    r = mujoco.Renderer(m, H, W, max_geom=12000); cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 3.9, 140, -17; move = mujoco.mjtCatBit.mjCAT_DYNAMIC
    opt, pert, base = mujoco.MjvOption(), mujoco.MjvPerturb(), m.body("base").id; spot = [np.array([1.15*(k//3 - .5), 1.15*(k % 3 - 1)]) for k in range(len(sims))]; look = None
    with imageio.get_writer(file, fps=25, quality=9, macro_block_size=None) as out:
        for i in range(int(SECONDS*25)):
            now = [f[min(i, len(f) - 1)] for _, f in sims]; up = [not (fell and i >= len(f) - 1) for fell, f in sims]
            want = np.array([np.mean([q[:2] for (_, q, _, _), u in zip(now, up) if u], 0) if any(up) else look[:2]]).ravel(); look = want if look is None else look + .08*(want - look); cam.lookat[:] = *look, .36
            for k, ((t, q, cmd, force), ok) in enumerate(zip(now, up)):
                d.qpos[:] = q; d.qpos[:2] += spot[k]; mujoco.mj_forward(m, d); d.light_xpos[0, :2] = cam.lookat[:2] + (1, -1); n0 = 0
                if k == 0: r.update_scene(d, cam)
                else: n0 = r.scene.ngeom; mujoco.mjv_addGeoms(m, d, opt, pert, move, r.scene)
                for g in range(n0, r.scene.ngeom):
                    if not ok and r.scene.geoms[g].category == move: r.scene.geoms[g].rgba[:3] = (.85, .1, .1)
                if ok and np.linalg.norm(force) > 1:
                    g = r.scene.geoms[r.scene.ngeom]; tip = d.xpos[base] + (0, 0, .12); u = force/np.linalg.norm(force)
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([1, .85, 0, 1], np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, .03, tip - .55*u, tip - .1*u); r.scene.ngeom += 1
            im = Image.fromarray(r.render()); p = ImageDraw.Draw(im); p.rectangle((0, 0, W, 48), fill=(20, 20, 24))
            p.text((8, 4), name, font=font(17), fill=(255, 190, 90) if name.startswith("OLD") else (150, 220, 255))
            p.text((8, 26), f"fell in {falls} of {TRIALS} trials", font=font(15), fill="white"); p.text((W - 112, 14), f"up: {sum(up)} of {len(up)}", font=font(17), fill=(120, 255, 140) if all(up) else (255, 130, 130))
            out.append_data(np.asarray(im))
    r.close(); return file


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies", nargs="*", help="NAME=file.onnx,hip,knee,ankle"); p.add_argument("--clips", nargs="*", default=list(CLIPS))
    p.add_argument("--out", type=Path, default=Path("videos/difficulty")); p.add_argument("--workers", type=int, default=5); a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    P = {n: (v.split(",")[0], *map(float, v.split(",")[1:])) for n, v in (x.split("=", 1) for x in a.policies)} or POLICIES; counts = {}
    for c in [k for k in CLIPS if any(x in k for x in a.clips)]:
        title, card, walks, cols = CLIPS[c]; todo = []; width, top = W*len(cols), 96
        with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(a.workers) as ex:
            jobs = [dict(policy=str(f), hip=h, knee=k, ankle=n, seed=s, seconds=SECONDS, keep=s < SHOWN, **cond) for f, h, k, n in P.values() for _, cond in cols for s in range(TRIALS)]
            R = iter(list(ex.map(trial, jobs, chunksize=2)))
            for i, n in enumerate(P):
                for j, (t, cond) in enumerate(cols):
                    rs = [next(R) for _ in range(TRIALS)]; falls = sum(f for f, _ in rs); counts.setdefault(c, {}).setdefault(n, {})[t] = falls; todo.append((n, rs[:SHOWN], falls, cond["load"], f"{tmp}/{i}_{j}.mp4"))
                print(f"{c:22s}{n:26s}", "  ".join(f"{t}: {x}/{TRIALS}" for t, x in counts[c][n].items()), flush=True)
            files = list(ex.map(panel, todo)); shown = Image.new("RGB", (width, top + H*len(P)), (18, 20, 28)); q = ImageDraw.Draw(shown); y = 150
            kg = mass((5, 5)); lines = [x.replace("{forces}", "For this %.0f kg robot: 0.2 m/s is %.0f to %.0f N, 0.5 m/s is %.0f to %.0f N." % (kg, *(kg*v/s for v in (.2, .5) for s in (.35, .15)))) for x in card]
            q.text((60, 60), title, font=font(46), fill="white")
            for x in lines + ["", "SIMULATION. Motor limits (hip / knee / ankle): " + (",  ".join(f"{n} {h:g}/{k:g}/{z:g} Nm" for n, (_, h, k, z) in P.items()) if len({v[1:] for v in P.values()}) > 1 else "%g / %g / %g Nm for every policy." % next(iter(P.values()))[1:]), f"6 robots shown per panel; fall counts are from {TRIALS} trials of {SECONDS:.0f} s each."]:
                q.text((60, y), x, font=font(25), fill=(255, 200, 120) if x.startswith("Known") else (215, 220, 230)); y += 52
            with imageio.get_writer(a.out/f"{c}.mp4", fps=25, macro_block_size=None, codec="libx264", output_params=["-crf", "26", "-preset", "slow", "-movflags", "+faststart"]) as out:
                for _ in range(CARD*25): out.append_data(np.asarray(shown))
                for i, now in enumerate(zip(*[imageio.get_reader(f) for f in files])):
                    t = i/25; phase = "standing" if not walks or t < 2 or t >= 12 else "WALKING forward, 0.2 m/s"
                    bar = Image.new("RGB", (width, top), (240, 240, 240)); q = ImageDraw.Draw(bar); q.text((14, 10), title, font=font(27), fill="black")
                    q.text((width - 640, 13), f"SIMULATION   {t:4.1f} s   now: {phase}", font=font(22), fill=(170, 60, 0) if "WALK" in phase else (40, 40, 40)); q.rectangle((0, 52, width, top), fill=(60, 66, 80))
                    for j, (x, _) in enumerate(cols): q.text((W*j + 12, 60), x, font=font(24), fill="white")
                    out.append_data(np.vstack([np.asarray(bar)] + [np.hstack(now[k:k+len(cols)]) for k in range(0, len(now), len(cols))]))
        print("wrote", a.out/f"{c}.mp4", flush=True); (a.out/"falls.json").write_text(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
