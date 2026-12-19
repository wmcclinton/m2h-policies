import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import mujoco,numpy as np
from concurrent.futures import ProcessPoolExecutor
from robust_suite import *
S=dict(enc=1.,drift=0.,imu=1.,gyro=.01,stale=.0)
def f(a):
    fr=[]; r=run(frames=fr,**a); q=np.degrees(np.array([x[1][7:19] for x in fr[50:]] or [np.zeros(12)])); return r["fell"],r["vel"],r["lifts"],(q[:,[4,10]]<-42).mean(),np.median(q[:,[3,9]]),np.percentile(q[:,[4,10]],5)
if __name__=="__main__":
    P=dict(x.split("=") for x in sys.argv[1:]); C=[(v,l) for l in ((0,0),(5,5)) for v in (.1,.2,.3)]
    J=[dict(policy=p,load=l,seed=s,seconds=12.,vx=v,hip=5.,knee=5.,**S) for p in P.values() for v,l in C for s in range(6)]
    with ProcessPoolExecutor(6) as ex: Z=iter(list(ex.map(f,J)))
    for p in P:
        for v,l in C:
            z=[next(Z) for _ in range(6)]; print(f"{p:22s} {l[0]} lb, told {v}: falls {sum(x[0] for x in z)}/6  speed {np.mean([x[1][0] for x in z]):+.2f}  steps/s {np.mean([x[2] for x in z]):.1f}  ankle on stop {np.mean([x[3] for x in z]):4.0%}  knee {np.median([x[4] for x in z]):3.0f}")
