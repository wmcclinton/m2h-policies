#!/usr/bin/env python3
"""Run the standard set of evaluate.py tests on a policy and print a table.

    python bhl/suite.py POLICY.onnx [--robot legs] [--torque 4 --ankle 3.5] [--trials 20] [--json out.json]
"""
import argparse
import json

from evaluate import batch

TESTS = [("stand", (0, 0, 0), {}), ("stand, push 0.3 m/s", (0, 0, 0), dict(push=.3)), ("stand, push 0.4 m/s", (0, 0, 0), dict(push=.4)),
         ("stand, 40 ms latency", (0, 0, 0), dict(latency_ms=40.)), ("forward 0.10", (.1, 0, 0), {}), ("forward 0.15", (.15, 0, 0), {}),
         ("forward 0.20", (.2, 0, 0), {}), ("backward 0.10", (-.1, 0, 0), {}), ("sideways 0.10", (0, .1, 0), {}),
         ("turn 0.3 rad/s", (0, 0, .3), {}), ("forward 0.15, push 0.3, 40 ms", (.15, 0, 0), dict(push=.3, latency_ms=40.)),
         ("forward 0.15, slippery 0.5", (.15, 0, 0), dict(friction=.5)), ("forward 0.15, +1 kg", (.15, 0, 0), dict(payload=1.))]


def main():
    p = argparse.ArgumentParser(); p.add_argument("policy"); p.add_argument("--robot", default="legs"); p.add_argument("--json")
    p.add_argument("--torque", type=float, default=4.); p.add_argument("--ankle", type=float, default=3.5)
    p.add_argument("--trials", type=int, default=20); p.add_argument("--workers", type=int, default=20)
    a = p.parse_args(); out = {}
    tests = TESTS + ([("no weights, stand", (0, 0, 0), dict(weights=0.)), ("no weights, forward 0.15", (.15, 0, 0), dict(weights=0.))]
                     if a.robot == "legs" else [("stand, arms swinging", (0, 0, 0), dict(reach=1.)), ("forward 0.15, arms swinging", (.15, 0, 0), dict(reach=1.))])
    print(f"{'test':32s} falls   vx     vy     wz   steps/s  ankle rms  ankle@limit  outside  tilt")
    for name, c, kw in tests:
        r = out[name] = batch(a.policy, c, a.trials, a.workers, robot=a.robot, torque=a.torque, ankle=a.ankle, **kw); v = r["velocity"]
        print(f"{name:32s} {r['falls']:2d}/{a.trials} {v[0]:+.2f}  {v[1]:+.2f}  {v[2]:+.2f}   {r['steps_per_s']:.1f}     {r['ankle_rms']:.2f} Nm     "
              f"{r['ankle_saturated']:5.1%}     {r['outside']:4.0%}    {r['max_tilt']:.0f}", flush=True)
    print("total falls", sum(r["falls"] for r in out.values()), "of", a.trials*len(out))
    if a.json: json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
