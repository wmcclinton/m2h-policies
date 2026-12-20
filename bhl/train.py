#!/usr/bin/env python3
"""Fine-tune a leg policy with PPO, starting from a policy that already runs on the robot.

    python bhl/train.py --robot legs --task step --seed-policy policy_biped_4Nm.onnx --out runs/bhl/legs_step
"""
import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from env import DT, HybridEnv, mirror_act, mirror_obs, task  # noqa: E402
from nets import ActorCritic, RunningNorm  # noqa: E402

HIDDEN = (256, 128, 128)          # the robot's policies


def load_actor(net, path):
    import onnx
    from onnx import numpy_helper
    weights = {i.name: torch.tensor(numpy_helper.to_array(i).copy()) for i in onnx.load(str(path)).graph.initializer}
    weights = {k.removeprefix("actor."): v for k, v in weights.items()}; have, want = weights["0.weight"], net.actor[0].weight
    if have.shape != want.shape:                          # a policy with memory: start by ignoring the older frames
        wide = torch.zeros_like(want); wide[:, -have.shape[1]:] = have; weights["0.weight"] = wide
    net.actor.load_state_dict(weights)


def export(net, path):
    torch.onnx.export(net.actor, (torch.zeros(1, net.actor[0].in_features),), str(path), input_names=["obs"], output_names=["actions"],
                      opset_version=17, dynamo=False)


class Teacher(torch.nn.Module):
    """A finished policy of any size; it reads the newest frames of a longer memory."""
    def __init__(self, path):
        super().__init__(); import onnx
        from onnx import numpy_helper
        w = {i.name.removeprefix("actor."): torch.tensor(numpy_helper.to_array(i).copy()) for i in onnx.load(str(path)).graph.initializer}
        ks = sorted({int(k.split(".")[0]) for k in w}); self.n = w[f"{ks[0]}.weight"].shape[1]; layers = []
        for k in ks:
            l = torch.nn.Linear(*w[f"{k}.weight"].shape[::-1]); l.weight.data, l.bias.data = w[f"{k}.weight"], w[f"{k}.bias"]; layers += [l, torch.nn.ELU()]
        self.net = torch.nn.Sequential(*layers[:-1])

    @torch.no_grad()
    def forward(self, obs): return self.net(obs[:, -self.n:])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=("step", "walk", "stand", "robust", "robust2"), default="step")
    p.add_argument("--robot", choices=("legs", "hybrid"), default="legs"); p.add_argument("--ankle", type=float, default=3.5)
    p.add_argument("--seed-policy", type=Path); p.add_argument("--resume", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--envs", type=int, default=1024); p.add_argument("--iterations", type=int, default=1500)
    p.add_argument("--steps", type=int, default=24); p.add_argument("--threads", type=int, default=8)
    p.add_argument("--torque", type=float, default=4.); p.add_argument("--std", type=float, default=.3)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=25, help="iterations that train only the critic")
    p.add_argument("--push-from", type=int, default=200, help="iteration at which pushes start; full strength 400 later")
    p.add_argument("--gpu", action="store_true", help="simulate on the GPU with MuJoCo Warp")
    p.add_argument("--reward", nargs="*", default=[], help="override weights, e.g. ankle_effort=-.1")
    p.add_argument("--push", type=float); p.add_argument("--push-ramp", type=int, default=400)
    p.add_argument("--hip", type=float, help="hip torque limit if different from --torque")
    p.add_argument("--history", type=int, default=0, help="robust task: extra past frames the policy sees")
    p.add_argument("--hidden", type=int, nargs="*", default=HIDDEN)
    p.add_argument("--teacher", type=Path, help="policy to copy first, for a network of another size")
    p.add_argument("--copy", type=int, default=150, help="iterations spent copying the teacher"); p.add_argument("--width", type=float)
    p.add_argument("--end-stops", type=float, nargs=3, metavar=("FROM", "TO", "ITERATIONS"), help="change the near_limit weight gradually")
    p.add_argument("--ankle-stop", type=float, help="robust2: ankle pitch end stop in the training simulation [rad]")
    p.add_argument("--track-width", type=float, help="velocity error^2 scale; wider still rewards getting closer when far off")
    p.add_argument("--reset-std", type=float, help="exploration to start with when resuming")
    p.add_argument("--easy", action="store_true", help="robust2: light weights, flat floor, good sensors and motors, no harness, faster commands; to learn a gait first")
    p.add_argument("--level-down", type=float, help="robust: how much easier the pushes get after a fall; smaller keeps them harder")
    p.add_argument("--com-x", type=float, help="robust: where the weight should stand, ahead of the foot centre [m]")
    p.add_argument("--level-start", type=float, help="robust: push level of every robot at the start")
    p.add_argument("--guide-clean", action="store_true", help="with --noise: always imitate what --guide would do with normal sensors, which teaches filtering")
    p.add_argument("--noise", type=float, help="robust: strength of the heavy sensor noise (robust_env._noise), 0 to 1")
    p.add_argument("--guide", type=Path, help="robust: policy to imitate for 1.6 s after a push while standing")
    p.add_argument("--guide-weight", type=float, nargs=2, default=(1., 600), metavar=("WEIGHT", "ITERATIONS"), help="fades to zero over ITERATIONS")
    p.add_argument("--load", type=float, nargs=2, metavar=("FROM", "TO"), help="weight on each shoulder [lb]")
    p.add_argument("--bare", type=float, help="share of robots with no shoulder weights"); p.add_argument("--max-delay", type=int, help="longest delay of the motor targets, in steps of 4 ms; robust tasks up to 20, others up to 10")
    p.add_argument("--minutes", type=float, default=1e9)
    a = p.parse_args()
    torch.manual_seed(a.seed); torch.set_num_threads(max(1, min(a.threads, 6)))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    job = task(a.task, robot=a.robot, torque=a.torque, ankle=a.ankle, hip=a.hip, history=a.history)
    for item in a.reward: k, v = item.split("="); job.rewards[k] = float(v)
    if a.push is not None: job.push = a.push
    if a.width: job.width = a.width
    if a.load: job.load_lb = tuple(a.load)
    if a.bare is not None: job.bare = a.bare
    if a.max_delay is not None: job.max_delay = a.max_delay
    if a.easy: job.load_lb, job.slope, job.strength, job.hang, job.enc0, job.enc_rate, job.imu0, job.vx, job.stand_fraction = (4.5, 6.), 1e-3, (.95, 1.), 0., .02, .0005, .015, (-.25, .45), .2
    if a.track_width: job.track_width = a.track_width
    if a.ankle_stop: job.ankle_stop = a.ankle_stop
    if a.com_x is not None: job.com_x = a.com_x
    if a.level_down: job.level_down = a.level_down
    if a.noise: job.noise = a.noise; job.enc0, job.enc_max, job.imu0 = .09, .15, .07
    guide = Teacher(a.guide).to(dev) if a.guide else None
    robust = a.task.startswith("robust"); teacher = Teacher(a.teacher).to(dev) if a.teacher else None
    if robust:
        from robust_env import RobustEnv
        env = RobustEnv(job, a.envs, a.seed)
        if a.level_start: env.level[:] = a.level_start
    elif a.gpu:
        from gpu_env import GpuEnv
        env = GpuEnv(job, a.envs, a.seed)
    else: env = HybridEnv(job, a.envs, a.seed, a.threads)
    net = ActorCritic(env.obs_dim, env.critic_dim, 12, tuple(a.hidden), a.std); norm = RunningNorm(env.critic_dim)
    if a.seed_policy: load_actor(net, a.seed_policy)
    if a.resume:
        k = torch.load(a.resume, map_location="cpu", weights_only=False)
        have, want = k["net"]["actor.0.weight"], net.actor[0].weight
        if have.shape[1] < want.shape[1]:                  # longer memory than before: start by ignoring the older frames
            wide = torch.zeros_like(want.data); wide[:, -have.shape[1]:] = have; k["net"]["actor.0.weight"] = wide
        net.load_state_dict(k["net"]); norm.load_state_dict(k["norm"]); a.warmup = 0
        if a.reset_std: net.log_std.data.fill_(float(np.log(a.reset_std)))
    net.to(dev); norm.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr); lr = a.lr
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"config.json").write_text(json.dumps(dict(task=asdict(env.t), args={k: str(v) for k, v in vars(a).items()}), indent=1))
    T, N = a.steps, a.envs; tt = lambda x: torch.as_tensor(x, device=dev, dtype=torch.float32)
    obs, cob = map(tt, env.observe()); start = time.time(); writer = None; log = open(a.out/"progress.csv", "w", newline="")
    gamma, lam = .99, .95
    for it in range(a.iterations):
        if a.end_stops: f, g, n = a.end_stops; env.t.rewards["near_limit"] = f + (g - f)*min(1., it/n)
        t0 = time.time(); env.push_scale = min(1., max(0., (it - a.push_from)/a.push_ramp)); B = {k: [] for k in "o c a lp v r d mu sd g k".split()}
        for _ in range(T):
            norm.update(cob); c = norm(cob); caught = ((env.since < 40) & ~(env.cmd.abs() > .05).any(1)).float() if guide else torch.zeros(N, device=dev)
            if a.guide_clean: caught = torch.ones(N, device=dev)
            with torch.no_grad(): want = guide(env.clean() if a.guide_clean else obs) if guide else caught[:, None]
            act, lp, mu, sd = net.act(obs)
            with torch.no_grad(): v = net.value(c)
            o2, c2, r, fell, over, final = env.step(act if a.gpu or robust else act.cpu().numpy())
            r = tt(r)
            if over.any():
                with torch.no_grad(): r = r + gamma*tt(over)*net.value(norm(tt(final)))
            for k, x in zip(B, (obs, c, act, lp, v, r, tt(fell | over), mu, sd, caught, want)): B[k].append(x)
            obs, cob = tt(o2), tt(c2)
        B = {k: torch.stack(x) for k, x in B.items()}; sim = time.time() - t0
        with torch.no_grad():
            nxt = net.value(norm(cob)); adv = torch.zeros_like(B["r"]); g = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                live = 1 - B["d"][t]; g = B["r"][t] + gamma*nxt*live - B["v"][t] + gamma*lam*live*g
                adv[t] = g; nxt = B["v"][t]
            ret = (adv + B["v"]).reshape(-1); adv = ((adv - adv.mean())/(adv.std() + 1e-8)).reshape(-1)
        F = {k: x.reshape(T*N, *x.shape[2:]) for k, x in B.items()}; kls, vls = [], []; actor = it >= a.warmup; far = False
        if teacher and it == a.copy:          # Adam is tuned to the tiny gradients of copying; kept, its first PPO steps wreck the policy
            lr = 5e-5; opt = torch.optim.Adam(net.parameters(), lr=lr)
        for _ in range(5):
            for i in torch.randperm(T*N, device=dev).chunk(4):
                lp, ent, v, mu, sd = net.evaluate(F["o"][i], F["c"][i], F["a"][i])
                vc = F["v"][i] + (v - F["v"][i]).clamp(-.2, .2)
                vl = torch.max((v - ret[i])**2, (vc - ret[i])**2).mean(); loss = vl
                if teacher and it < a.copy: loss = loss + 4*((mu - teacher(F["o"][i]))**2).mean()
                elif actor and not far:
                    ratio = torch.exp(lp - F["lp"][i])
                    sur = -torch.min(ratio*adv[i], ratio.clamp(.8, 1.2)*adv[i]).mean()
                    sym = ((net.actor(mirror_obs(F["o"][i].unflatten(1, (-1, 45))).flatten(1)) - mirror_act(mu).detach())**2).mean()
                    loss = loss + sur - .003*ent.mean() + .2*sym
                    if guide and it < a.guide_weight[1]:
                        loss = loss + a.guide_weight[0]*(1 - it/a.guide_weight[1])*(((mu - F["k"][i])**2).mean(1)*F["g"][i]).sum()/F["g"][i].sum().clamp(min=1)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                with torch.no_grad():
                    net.log_std.clamp_(np.log(.12), np.log(.6))
                    kls.append((torch.log(sd/F["sd"][i]) + (F["sd"][i]**2 + (F["mu"][i] - mu)**2)/(2*sd**2) - .5).sum(-1).mean().item())
                    far = far or (kls[-1] > .06 and not (teacher and it < a.copy))      # moved too far: only the critic learns until the next batch
                vls.append(vl.item())
        kl = float(np.mean(kls))
        if actor and not (teacher and it < a.copy):
            lr = max(1e-5, lr/1.5) if kl > .02 else min(1e-3, lr*1.5) if kl < .007 else lr
            for g in opt.param_groups: g["lr"] = lr
        s = env.pop_stats(); el = (time.time() - start)/60
        if s:
            row = dict(it=it + 1, minutes=round(el, 2), sps=int(N*T/(time.time() - t0)), kl=kl, lr=lr, value_loss=np.mean(vls),
                       std=net.log_std.exp().mean().item(), **s)
            if writer is None: writer = csv.DictWriter(log, row); writer.writeheader()
            writer.writerow({k: f"{v:.5g}" for k, v in row.items()}); log.flush()
            if it % 10 == 9 or it < 3:
                print(f"it {it+1:4d} {el:5.1f} min {row['sps']:6d} sps sim {sim:.2f}s | ret {s['ret']:6.1f} len {s['seconds']:4.1f}s "
                      f"falls {s['fall_rate']:.2f} lin {s['track_lin']:.1f} yaw {s['track_yaw']:.1f} air {s['air_time']:.2f} stuck {s['stuck']:.1f} "
                      f"sat {s['saturation']:.2f} | kl {kl:.4f} lr {lr:.0e} std {row['std']:.2f}", flush=True)
        last = it + 1 == a.iterations or el > a.minutes
        if it % 50 == 49 or last:
            torch.save(dict(net=net.state_dict(), norm=norm.state_dict(), it=it + 1), a.out/"latest.pt")
            if it % 1000 == 999: torch.save(dict(net=net.state_dict(), norm=norm.state_dict(), it=it + 1), a.out/f"checkpoint_{it+1:05d}.pt")
            cpu = ActorCritic(env.obs_dim, env.critic_dim, 12, tuple(a.hidden)); cpu.load_state_dict({k: v.cpu() for k, v in net.state_dict().items()})
            export(cpu, a.out/f"policy_{it+1:04d}.onnx")
        if last: break
    print("done", flush=True)


if __name__ == "__main__":
    main()
