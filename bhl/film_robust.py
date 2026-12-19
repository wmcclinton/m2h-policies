#!/usr/bin/env python3
"""Side-by-side robustness videos: one panel per policy, 12 simulated robots in each, all given the same conditions.

    python bhl/film_robust.py --out videos/robust                       # the policies in POLICIES
    python bhl/film_robust.py --out X --clips shoved-heavy NAME=policy.onnx,hip,knee,ankle ...

Robot k in every panel gets the same weights, sensor errors, floor friction and shoves. The robots are seeds 0 to 11, not picked.
Robots that fall turn red and stay where they fell. Yellow arrows are shoves. The caption counts falls over all trials.
"""
import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate import HERE
from robust_suite import BAD, REAL, run

ROOT = HERE.parent/"policies"
POLICIES = {"OLD: legs_step": (ROOT/"legs_step/policy.onnx", 4, 4, 3.5), "NEW: robust_memory": (ROOT/"robust_memory/policy.onnx", 4, 4, 3.5),
            "NEW: robust_plain": (ROOT/"robust_plain/policy.onnx", 4, 4, 3.5), "NEW: robust_memory_hip5": (ROOT/"robust_memory_hip5/policy.onnx", 5, 4, 3.5)}
CLIPS = {                             # name: (what is shown, conditions)
    "shoved-light": ("Standing, 5 lb per shoulder, shoved at 0.3 m/s", dict(REAL, load=(5, 5), shove=.3)),
    "shoved-heavy": ("Standing, 10 lb per shoulder, shoved at 0.2 m/s", dict(REAL, load=(10, 10), shove=.2)),
    "shoved-hard": ("Standing, 5 lb per shoulder, shoved at 0.4 m/s", dict(REAL, load=(5, 5), shove=.4)),
    "walking-bad-sensors": ("Walking, 5 lb left and 10 lb right, bad encoders and IMU", dict(BAD, load=(5, 10), vx=.2)),
    "walk-then-stand": ("Walk 6 s, then stand. 10 lb per shoulder, real sensors", dict(REAL, load=(10, 10), vx=.2, until=8.)),
    "staggered-start": ("Start with one foot ahead, 5 to 10 lb per shoulder", dict(REAL, load=(5, 10), stagger=True))}
SHOWN, TRIALS, SECONDS, W, H = 12, 40, 14., 640, 440


def font(size):
    for f in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(f).exists(): return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def trial(a):
    frames = [] if a.pop("keep") else None; r = run(frames=frames, **a)
    return r["fell"], frames


def panel(a):
    """Render one policy's robots to a video file. Frames go straight to disk: a clip is over 1 GB uncompressed."""
    name, sims, count, file = a; m = mujoco.MjModel.from_xml_path(str(HERE/"model/legs.xml")); d = mujoco.MjData(m)
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    r = mujoco.Renderer(m, H, W, max_geom=20000); cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 5.2, 140, -20
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb(); big, small = font(24), font(19); out = imageio.get_writer(file, fps=25, quality=9, macro_block_size=None)
    spot = [np.array([1.1*(k//4 - 1), 1.1*(k % 4 - 1.5)]) for k in range(len(sims))]; base = m.body("base").id
    for i in range(int(SECONDS*25)):
        now = [f[min(i, len(f) - 1)] for _, f in sims]; up = [not (fell and i >= len(f) - 1) for fell, f in sims]
        cam.lookat[:] = [np.mean([q[0] for (_, q, _, _), u in zip(now, up) if u] or [0]), 0, .35]
        for k, ((t, q, cmd, force), ok) in enumerate(zip(now, up)):
            d.qpos[:] = q; d.qpos[:2] += spot[k]; mujoco.mj_forward(m, d); d.light_xpos[0, :2] = cam.lookat[:2] + (1, -1)
            if k == 0: r.update_scene(d, cam)
            else: n0 = r.scene.ngeom; mujoco.mjv_addGeoms(m, d, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, r.scene)
            for g in range(0 if k == 0 else n0, r.scene.ngeom):
                if not ok and (k or r.scene.geoms[g].category == mujoco.mjtCatBit.mjCAT_DYNAMIC): r.scene.geoms[g].rgba[:3] = (.85, .1, .1)
            if ok and np.linalg.norm(force) > 1:
                g = r.scene.geoms[r.scene.ngeom]; tip = d.xpos[base] + (0, 0, .12); u = force/np.linalg.norm(force)
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([1, .85, 0, 1], np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, .03, tip - .55*u, tip - .1*u); r.scene.ngeom += 1
        im = Image.fromarray(r.render()); p = ImageDraw.Draw(im); p.rectangle((0, 0, W, 62), fill=(20, 20, 24))
        p.text((12, 6), name, font=big, fill=(255, 190, 90) if name.startswith("OLD") else (150, 220, 255)); p.text((12, 36), count, font=small, fill="white")
        p.text((W - 190, 10), f"standing: {sum(up)} of {len(up)}", font=small, fill=(120, 255, 140) if all(up) else (255, 130, 130)); out.append_data(np.asarray(im))
    out.close(); r.close(); return file


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies", nargs="*", help="NAME=file.onnx,hip,knee,ankle"); p.add_argument("--clips", nargs="*", default=list(CLIPS))
    p.add_argument("--out", type=Path, default=Path("videos/robust")); p.add_argument("--workers", type=int, default=4); a = p.parse_args()
    P = {n: (v.split(",")[0], *map(float, v.split(",")[1:])) for n, v in (x.split("=", 1) for x in a.policies)} or POLICIES; a.out.mkdir(parents=True, exist_ok=True)
    for c in a.clips:
        title, conditions = CLIPS[c]; todo, cols = [], 2 if len(P) > 1 else 1
        with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(a.workers) as ex:
            jobs = [dict(policy=str(f), hip=h, knee=k, ankle=n, seed=s, seconds=SECONDS, keep=s < SHOWN, **conditions) for f, h, k, n in P.values() for s in range(TRIALS)]
            R = iter(list(ex.map(trial, jobs, chunksize=2)))
            for i, (n, (_, hip, knee, ankle)) in enumerate(P.items()):
                rs = [next(R) for _ in range(TRIALS)]; falls = sum(f for f, _ in rs); print(f"{c:22s}{n:28s} falls {falls} of {TRIALS}", flush=True)
                todo.append((n, rs[:SHOWN], f"fell in {falls} of {TRIALS} trials   (hip/knee/ankle limit {hip:g}/{knee:g}/{ankle:g} Nm)", f"{tmp}/{i}.mp4"))
            files = list(ex.map(panel, todo)); bar = Image.new("RGB", (W*cols, 44), (240, 240, 240))
            ImageDraw.Draw(bar).text((12, 9), title + ".  SIMULATION", font=font(24), fill="black"); bar = np.asarray(bar); blank = np.zeros((H, W, 3), np.uint8)
            with imageio.get_writer(a.out/f"{c}.mp4", fps=25, quality=7, macro_block_size=None) as out:
                for now in zip(*[imageio.get_reader(f) for f in files]):
                    now = [*now] + [blank]*(-len(now) % cols); out.append_data(np.vstack([bar] + [np.hstack(now[i:i+cols]) for i in range(0, len(now), cols)]))
        print("wrote", a.out/f"{c}.mp4", flush=True)


if __name__ == "__main__":
    main()
