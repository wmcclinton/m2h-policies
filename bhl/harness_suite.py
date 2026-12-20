"""Harness start on CPU MuJoCo: the policy starts while the trunk is held, then the robot is released and must stand for the rest of 12 s.

    python bhl/harness_suite.py NAME=policy.onnx,hip,knee,ankle ...

err: calibration error of every joint, up to this many degrees. held: seconds held with the policy running. lift: feet above the floor.
"""
import sys
import numpy as np, mujoco, onnxruntime as ort
from concurrent.futures import ProcessPoolExecutor
from robust_suite import *
def one(a):
    pol,seed,load,err,held,lift,lim=a; rng=np.random.default_rng(seed); m=mujoco.MjModel.from_xml_path(str(HERE/"model/legs.xml")); m.opt.timestep=.001
    for s,lb in zip(("left","right"),load): b=m.body(f"weight_{s}").id; k=lb*LB/m.body_mass[b]; m.body_mass[b]*=k; m.body_inertia[b]*=k
    d=mujoco.MjData(m); mujoco.mj_setConst(m,d); o=ort.SessionOptions(); o.intra_op_num_threads=1; net=ort.InferenceSession(pol,o,providers=["CPUExecutionProvider"])
    n=net.get_inputs()[0].shape[1]; mem=np.zeros(n,np.float32); j=[m.joint(x).id for x in LEGS]; lq,lv=m.jnt_qposadr[j],m.jnt_dofadr[j]; lo,hi=m.jnt_range[j].T
    bias=rng.uniform(-1,1,12)*np.radians(err); d.qpos[lq]=LEG_DEFAULT-bias; mujoco.mj_kinematics(m,d); feet=[m.geom("foot_left").id,m.geom("foot_right").id]
    z=-min(d.geom_xpos[g,2]-np.abs(d.geom_xmat[g].reshape(3,3)[2])@m.geom_size[g] for g in feet)+lift; d.qpos[2]=z; mujoco.mj_forward(m,d); h0=d.subtree_com[1,2]
    L=np.array([lim[0]]*3+[lim[1]]+[lim[2]]*2+[lim[0]]*3+[lim[1]]+[lim[2]]*2); tgt=LEG_DEFAULT.copy(); prev=np.zeros(12)
    for i in range(300):
        f=np.r_[0,0,0,d.sensor("gyro").data+rng.normal(0,.05,3),gravity_in_body(d.sensor("quat").data)+rng.normal(0,.01,3),d.qpos[lq]+bias-LEG_DEFAULT,d.qvel[lv],prev]
        mem=np.r_[mem[45:],f].astype(np.float32); prev=net.run(None,{net.get_inputs()[0].name:mem[None]})[0][0].astype(float); old,tgt=tgt,np.clip(prev*ACTION_SCALE+LEG_DEFAULT,lo,hi)
        for k in range(40):
            d.ctrl[:12]=np.clip(KP*((old if k<15 else tgt)-d.qpos[lq]-bias)-KD*d.qvel[lv],-L,L); d.qfrc_applied[:6]=0
            if i<held*25: d.qfrc_applied[:3]=4000*(np.array([0,0,z])-d.qpos[:3])-300*d.qvel[:3]; d.qfrc_applied[3:6]=-600*d.qpos[4:7]*np.sign(d.qpos[3])-20*d.qvel[3:6]
            mujoco.mj_step(m,d)
        q=d.qpos[3:7]
        if 1-2*(q[1]**2+q[2]**2)<.7 or d.subtree_com[1,2]<.6*h0: return 1
    return 0
if __name__=="__main__":
    P={x.split("=")[0]:x.split("=")[1].split(",") for x in sys.argv[1:]}; N=30
    C={f"{l[0]}+{l[1]} err{e} held{h} lift{int(z*1000)}mm":(l,e,h,z) for l in ((5,5),(5,10),(10,10)) for e,h,z in ((0,1,0.),(4,0,0.),(4,1,0.),(4,1,.02),(4,4,.02))}
    J=[(p[0],s,l,e,h,z,tuple(map(float,p[1:]))) for p in P.values() for l,e,h,z in C.values() for s in range(N)]
    with ProcessPoolExecutor(int(__import__("os").environ.get("WORKERS",5))) as ex: Z=list(ex.map(one,J,chunksize=8))
    print("falls of",N); print(f"{'':34s}"+" ".join(f"{p:>14s}" for p in P))
    for i,c in enumerate(C): print(f"{c:34s}"+" ".join(f"{sum(Z[(k*len(C)+i)*N:(k*len(C)+i+1)*N]):14d}" for k in range(len(P))))
