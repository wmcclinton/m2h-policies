# what a policy does after a push while standing (no walking commands, training simulation).  catch.py NAME policy.onnx free|real
import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import warp; warp.config.quiet=True
import torch
from env import task,DT
from robust_env import RobustEnv
from train import Teacher
torch.manual_seed(3); N=4096; dev="cuda"
H,K,A=(map(float,sys.argv[4].split("/")) if len(sys.argv)>4 else (5.,5.,3.5)); job=task("robust2",torque=K,hip=H,ankle=A,history=Teacher(sys.argv[2]).n//45-1); job.stand_fraction=1.; job.hang=0.; job.episode=8.
if sys.argv[3]=="free": job.ankle_stop=-1.05
env=RobustEnv(job,N,11); env.max_steps=200; pi=Teacher(sys.argv[2]).cuda(); one=torch.ones(N,dtype=torch.bool,device=dev)
i=torch.arange(N,device=dev); V=torch.tensor([.2,.3,.4,.5],device=dev); vi=i%4; w=env.load.sum(1)
# push by hand at step 75 (3 s in): sudden velocity in a random direction; nothing else
env.level[:]=0; env.drift[:]=.2; env._reset(one); env.step_n[:]=0; env.push_at[:]=10**6; env.cmd[:]=0
env.observe(); env.hbuf[:]=env.frame[:,None]; obs=env.stack(); a=6.2832*torch.rand(N,device=dev)
alive=one.clone(); Z=lambda:torch.zeros(N,device=dev)
stop,sat,n,lifts,first,maxgap,lo=Z(),Z(),Z(),Z(),Z()+9,Z(),one.clone(); ok0=None; prev=env.contact.clone(); J=torch.zeros(N,12,device=dev)
for k in range(200):
    if k==75:
        ok0=alive.clone(); env.qvel[:,0]+=V[vi]*torch.cos(a); env.qvel[:,1]+=V[vi]*torch.sin(a)
    with torch.no_grad(): obs,_,_,fell,over,_=env.step(pi(torch.nan_to_num(obs)))
    alive&=~fell
    env.cmd[:]=0; env.push_at[:]=10**6
    if k>=75 and k<125:
        m=alive.float(); n+=m; ank=env.q[:,[4,10]]; stop+=m*(ank<-.733).any(1)
        tau=20*(env.target-env.q-env.q_bias)-2*env.qd; J+=m[:,None]*(tau.abs()>.95*env.limit).float(); sat+=m*((tau.abs()>.95*env.limit).any(1))
        up=(prev&~env.contact).any(1)&alive; lifts+=up; first=torch.where(up&(first>8),torch.full_like(first,(k-75)*DT),first)
        maxgap=torch.maximum(maxgap,m*(env.gap-torch.tensor([0,.15],device=dev)).norm(dim=1))
    prev=env.contact.clone()
print(f"{sys.argv[1]} ({sys.argv[3]} ankle stop): fell in 3 s before the push {1-ok0.float().mean():.0%}")
for nm,g in (("light <13 lb",w<13),("13-17 lb",(w>=13)&(w<=17)),("heavy >17 lb",w>17)):
    for v in range(4):
        m=ok0&g&(vi==v); s=lambda x:(x*m).sum()/m.sum(); r=n.clamp(min=1); d=torch.cos(a)
        f=(~alive).float(); side=lambda q:(f*(m&q)).sum()/(m&q).sum().clamp(min=1)
        print(f"  {nm:12s} {V[v]:.1f} m/s: falls {s(f):4.0%} (fwd {side(d>.7):4.0%} back {side(d<-.7):4.0%} side {side(d.abs()<=.7):4.0%}) | on ankle stop {s(stop/r):4.0%} motor at limit {s(sat/r):4.0%} | lifts {s(lifts):4.1f} first at {first[m].median():.2f}s widest step {100*s(maxgap):4.1f} cm")

m=ok0&(vi>0)&(vi<3); j=(J/n.clamp(min=1)[:,None])[m].mean(0).view(2,6).mean(0).tolist()
print("SUMMARY %s hip/knee/ankle %g/%g/%g Nm | falls at 0.3: %.0f%%  at 0.4: %.0f%%  | share of time at limit: hip_roll %.0f%% hip_yaw %.0f%% hip_pitch %.0f%% knee %.0f%% ankle_pitch %.0f%% ankle_roll %.0f%%"%(sys.argv[1],H,K,A,*[100*(~alive)[ok0&(vi==v)].float().mean().item() for v in (1,2)],*[100*x for x in j]))
