"""Falls and shaking with 0, 5 and 10 lb per shoulder, standing undisturbed, shoved, and with slow motors. CPU MuJoCo, 5 workers; run from the repo root on the PC."""
import sys; sys.path.insert(0, "bhl")
import inspect,numpy as np
from concurrent.futures import ProcessPoolExecutor
from robust_suite import run,REAL
P={"quiet":"runs/robust4/quiet/policy_3000.onnx","blend":"policies/robust_blend/policy.onnx","calm":"policies/robust_calm/policy.onnx","wide":"policies/robust_wide/policy.onnx","memory":"policies/robust_memory/policy.onnx","legs":"policies/legs_step/policy.onnx","biped_4Nm":"robot/snapshot/checkpoints/policy_biped_4Nm.onnx"}
def f(a): r=run(**a); return r["fell"],r["jerk"]*.25*57.3,np.array(r["rms"]).mean(0)
P={k:v for k,v in P.items() if __import__("os").path.exists(v)}
if __name__=="__main__":
    N=24; C={f"{w} lb, {n}":dict(load=(w,w),**kw) for w in (0,5,10) for n,kw in (("standing",{}),("shoved 0.2",dict(shove=.2)),("40 ms delay",dict(latency=40.)))}
    J=[dict(policy=p,seed=s,seconds=16.,hip=4.,knee=4.,ankle=3.5,**REAL,**c) for c in C.values() for p in P.values() for s in range(N)]
    with ProcessPoolExecutor(5) as ex: Z=iter(list(ex.map(f,J,chunksize=4)))
    print(f"falls of {N} / target jump per step [deg] / knee rms [Nm]"); print(" "*20+"".join(f"{p:>20s}" for p in P))
    for c in C:
        o=f"{c:20s}"
        for p in P: z=[next(Z) for _ in range(N)]; o+=f"{sum(x[0] for x in z):6d} {np.mean([x[1] for x in z]):6.2f} {np.mean([x[2][3] for x in z]):6.2f}"
        print(o)
