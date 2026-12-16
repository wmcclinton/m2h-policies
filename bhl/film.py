#!/usr/bin/env python3
"""Make the standard simulation videos of a policy: standing while pushed, short steps and, for the hybrid, moving arms.

    python bhl/film.py policies/legs_step/policy.onnx --robot legs --out videos/bhl
"""
import argparse
from pathlib import Path

from evaluate import film_to


def course(t):
    """Stand, forward, stand, backward, turn, stand."""
    for end, command in ((3, (0, 0, 0)), (13, (.15, 0, 0)), (16, (0, 0, 0)), (21, (-.1, 0, 0)), (27, (0, 0, .3))):
        if t < end: return command
    return 0, 0, 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policy"); p.add_argument("--robot", choices=("legs", "hybrid"), default="legs")
    p.add_argument("--torque", type=float, default=4.); p.add_argument("--ankle", type=float, default=3.5); p.add_argument("--out", type=Path, default=Path("videos/bhl"))
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True); kw = dict(robot=a.robot, torque=a.torque, ankle=a.ankle)
    videos = [("standing-pushed", dict(seconds=14., push=.3, seed=3)), ("short-steps", dict(schedule=course, seconds=30., seed=1))]
    if a.robot == "hybrid":
        videos.append(("arms-swinging", dict(schedule=lambda t: (.15, 0, 0) if 6 < t < 16 else (0, 0, 0), seconds=20., reach=1., seed=2)))
    for name, extra in videos:
        r = film_to(str(a.out/f"{a.robot}-{name}.mp4"), a.policy, **extra, **kw)
        print(f"{a.robot}-{name}.mp4: " + ("no fall" if r["fell"] is None else f"FELL at {r['fell']:.1f} s"))


if __name__ == "__main__":
    main()
