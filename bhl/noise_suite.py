#!/usr/bin/env python3
"""How well does a policy cope with bad sensors? One problem at a time, then all together. CPU MuJoCo, independent of the training code.

    python bhl/noise_suite.py NAME=policy.onnx,hip,knee,ankle ... --trials 24

Every trial: 16 s, weights of 5+5, 10+10 or 5+10 lb, the usual sensor errors (robust_suite.REAL), and shoves of 0.15 m/s while standing or walking
at 0.2 m/s (half each). 'shake' is how much the motor targets jump from step to step in robots that stay up, in degrees; lower is calmer.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from robust_suite import REAL, job

R = np.radians
TESTS = {
    "as on the robot": dict(gain=1.2, spike=.001), "encoder jitter 2 deg": dict(enc_sd=R(2)), "encoder jitter 4 deg": dict(enc_sd=R(4)), "encoder jitter 6 deg": dict(enc_sd=R(6)),
    "joint speed jitter 2 rad/s": dict(vel_sd=2.), "tilt jitter 3 deg": dict(tilt_sd=R(3)), "tilt jitter 5 deg": dict(tilt_sd=R(5)), "gyro jitter 25 deg/s": dict(gyro_sd=R(25)),
    "tilt 0.1 s late": dict(lag=.1), "tilt 0.2 s late": dict(lag=.2), "gyro 35% too fast": dict(gain=1.35), "gyro 35% too slow": dict(gain=.65),
    "spikes, 1 in 100": dict(spike=.01), "dropouts, 1 in 100": dict(drop=.01), "dropouts, 1 in 30": dict(drop=.033),
    "encoders off by 9 deg": dict(enc=9.), "IMU off by 12 deg": dict(imu=12.),
    "all, medium": dict(enc=4., imu=4., enc_sd=R(1.5), vel_sd=1., tilt_sd=R(1.5), gyro_sd=R(10), lag=.04, gain=1.2, spike=.003, drop=.003),
    "all, hard": dict(enc=6., imu=6., enc_sd=R(2.5), vel_sd=1.5, tilt_sd=R(2.5), gyro_sd=R(15), lag=.08, gain=1.25, spike=.006, drop=.008)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("policies", nargs="+")
    p.add_argument("--trials", type=int, default=24); p.add_argument("--workers", type=int, default=6); p.add_argument("--tests", nargs="*"); p.add_argument("--json"); p.add_argument("--first", type=int, default=0, help="first random seed"); a = p.parse_args()
    P = {n: (v.split(",")[0], *map(float, v.split(",")[1:])) for n, v in (x.split("=", 1) for x in a.policies)}; tests = [t for t in TESTS if not a.tests or any(x in t for x in a.tests)]
    plan = [(n, t, s) for t in tests for n in P for s in range(a.trials)]
    jobs = [dict(REAL, policy=P[n][0], hip=P[n][1], knee=P[n][2], ankle=P[n][3], seed=a.first + s, load=((5, 5), (10, 10), (5, 10))[s % 3], shove=.15, vx=.2*(s//3 % 2), **{k: v for k, v in TESTS[t].items() if k not in REAL}) for n, t, s in plan]
    for j, (_, t, _) in zip(jobs, plan): j.update(TESTS[t])
    with ProcessPoolExecutor(a.workers) as ex: rs = dict(zip(plan, ex.map(job, jobs, chunksize=2)))
    print(f"falls of {a.trials} / shake [deg] / rms ankle pitch torque [Nm]\n{'':28s}" + "".join(f"{n:>22s}" for n in P)); out = {n: {} for n in P}
    for t in tests:
        line = f"{t:28s}"
        for n in P:
            r = [rs[n, t, s] for s in range(a.trials)]; up = [x for x in r if not x["fell"]]; f = len(r) - len(up); sh = np.degrees(.25*np.mean([x["jerk"] for x in up])) if up else np.nan
            ank = np.sqrt(np.mean([np.square(x["rms"])[:, 4] for x in up])) if up else np.nan; line += f"{f:8d} {sh:6.2f} {ank:6.2f}"; out[n][t] = [f, sh, ank]
        print(line, flush=True)
    print(f"{'TOTAL':28s}" + "".join(f"{sum(v[0] for v in out[n].values()):8d}{'':14s}" for n in P) + f"   of {a.trials*len(tests)}")
    if a.json: json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__": main()
