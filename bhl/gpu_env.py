"""The env.py task on the GPU: thousands of robots stepped together by MuJoCo Warp, observations and rewards in torch.

Same 45 observations, 12 actions, randomisation and reward names as env.HybridEnv, whose model it reuses.
"""
import copy

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from env import ARM_HIGH, ARM_LOW, ARM_POSE, DT, LEG_DEFAULT, SIM_DT, SUB, training_model

wp.config.quiet = True


def rot_inv(q, v):
    w, u = q[:, :1], q[:, 1:]
    return v*(2*w*w - 1) - 2*w*torch.cross(u, v, dim=1) + 2*u*(u*v).sum(1, keepdim=True)


class GpuEnv:
    obs_dim, act_dim, critic_dim = 45, 12, 45 + 3 + 2 + 2 + 1 + 14 + 3
    ankles = [4, 5, 10, 11]
    FIELDS = ("body_mass body_inertia body_ipos body_pos body_subtreemass body_invweight0 dof_invweight0 dof_armature "
              "dof_frictionloss geom_friction actuator_gainprm actuator_biasprm actuator_forcerange").split()

    def __init__(self, task, n=8192, seed=0, variants=1024, device="cuda:0"):
        self.t, self.N, self.dev = task, n, device
        torch.manual_seed(seed); rng = np.random.default_rng(seed); u = rng.uniform
        m = training_model(task.robot); self.na = na = m.nu - 12; self.nq, self.nv = m.nq, m.nv
        m.opt.iterations, m.opt.ls_iterations = 12, 30
        aj = m.actuator_trnid[:, 0]; real = m.jnt_range.copy()       # targets and penalties keep the robot's real limits
        if task.ankle_stop: m.jnt_range[aj[[4, 10]], 0] = task.ankle_stop
        limit = np.full(12, task.torque); limit[self.ankles] = task.ankle
        if task.hip: limit[[0, 1, 2, 6, 7, 8]] = task.hip
        body = m.body("torso" if na else "base").id
        loads = [] if na else [m.body("weight_left").id, m.body("weight_right").id]
        extra = dict(h0=[], load=[], mass=[]); vals = {f: [] for f in self.FIELDS}; scratch = mujoco.MjData(m)
        for _ in range(variants):
            w = copy.copy(m)
            w.geom_friction[:, 0] = u(.4, 1.2)
            s = 1 + (u(-.5, 1.5) if na else u(-.4, .8))/w.body_mass[body]
            w.body_mass[body] *= s; w.body_inertia[body] *= s; w.body_ipos[body] += u(-.02, .02, 3)
            bare = task.bare > 0 and u() < task.bare
            for b in loads:                                  # 5 lb plates, loosely known mass and mounting point
                f = (u(.02, .1) if bare else u(*task.load_lb))*.45359237/w.body_mass[b] if task.load_lb else u(.85, 1.15); w.body_mass[b] *= f; w.body_inertia[b] *= f; w.body_pos[b] += u(-.03, .03, 3)
            w.dof_armature[6:] *= u(.6, 2.0); w.dof_frictionloss[6:] *= u(.3, 2.5)
            kp = np.r_[20*u(.85, 1.15, 12), np.full(na, 20.)]; kd = np.r_[2*u(.8, 1.2, 12), np.full(na, 1.)]
            lim = np.r_[limit*u(*task.strength), np.full(na, 10.)]
            w.actuator_gainprm[:, 0] = kp; w.actuator_biasprm[:, 1] = -kp; w.actuator_biasprm[:, 2] = -kd
            w.actuator_forcerange[:] = np.c_[-lim, lim]
            mujoco.mj_setConst(w, scratch)
            for f in self.FIELDS: vals[f].append(np.array(getattr(w, f)))
            scratch.qpos[:] = m.qpos0; scratch.qpos[m.jnt_qposadr[aj[:12]]] = LEG_DEFAULT; mujoco.mj_forward(w, scratch)
            feet = [scratch.geom_xpos[m.geom(f"foot_{k}").id, 2] for k in ("left", "right")]
            extra["h0"].append(scratch.subtree_com[1, 2] - np.mean(feet)); extra["mass"].append(w.body_mass.sum())
            extra["load"].append([w.body_mass[b]/.45359237 for b in loads])
        m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE; m.actuator_forcelimited[:] = 1
        d = mujoco.MjData(m); d.qpos[m.jnt_qposadr[aj[:12]]] = LEG_DEFAULT; d.qpos[m.jnt_qposadr[aj[12:]]] = ARM_POSE[:na]
        mujoco.mj_forward(m, d); foot = m.geom("foot_left").id
        d.qpos[2] = -(d.geom_xpos[foot, 2] - np.abs(d.geom_xmat[foot].reshape(3, 3)[2]) @ m.geom_size[foot])
        mujoco.mj_forward(m, d)
        self.M = mjw.put_model(m); pick = rng.integers(0, variants, n)
        for f in self.FIELDS:
            old = getattr(self.M, f); x = np.stack(vals[f])[pick].astype(np.float32)
            setattr(self.M, f, wp.array(x.reshape(n, old.shape[1], -1) if x.ndim > 2 else x, dtype=old.dtype, device=device))
        a, b = rng.uniform(0, 2*np.pi, n), task.slope*np.sqrt(rng.uniform(0, 1, n))        # a sloping floor is the same as tilted gravity
        self.down = torch.as_tensor(np.c_[np.sin(b)*np.cos(a), np.sin(b)*np.sin(a), -np.cos(b)], device=device, dtype=torch.float32)
        if task.slope: self.M.opt.gravity = wp.array((9.81*self.down).cpu().numpy(), dtype=wp.vec3, device=device)
        self.D = mjw.put_data(m, d, nworld=n, nconmax=24 + 8*bool(na), njmax=130 + 60*bool(na))
        self.M.opt.warn_overflow &= ~mjw.OverflowType.LS_ITERATIONS      # rare and harmless; contact overflow still warns
        with wp.ScopedCapture() as c: mjw.step(self.M, self.D)
        self.graph = c.graph
        g = lambda x: torch.as_tensor(np.asarray(x), device=device, dtype=torch.float32)
        ix = lambda x: torch.as_tensor(np.asarray(x).astype(np.int64), device=device)
        self.qpos, self.qvel, self.ctrl = (wp.to_torch(x) for x in (self.D.qpos, self.D.qvel, self.D.ctrl))
        self.warm, self.sens = wp.to_torch(self.D.qacc_warmstart), wp.to_torch(self.D.sensordata)
        self.q_adr, self.v_adr, self.arm_q = ix(m.jnt_qposadr[aj[:12]]), ix(m.jnt_dofadr[aj[:12]]), ix(m.jnt_qposadr[aj[12:]])
        self.low, self.high = g(real[aj[:12], 0]), g(real[aj[:12], 1])
        self.s = {k: slice(int(m.sensor(k).adr[0]), int(m.sensor(k).adr[0] + m.sensor(k).dim[0])) for k in
                  ("quat", "gyro", "linvel", "com", "touch_left", "touch_right", "footpos_left", "footpos_right", "footvel_left", "footvel_right")}
        self.q0, self.sens0, self.h0, self.foot_h0 = g(d.qpos), g(d.sensordata), float(d.subtree_com[1, 2]), float(d.geom_xpos[foot, 2])
        self.default, self.limit, self.arm0 = g(LEG_DEFAULT), g(limit), g(ARM_POSE)
        self.arm_low, self.arm_high = g(ARM_LOW), g(ARM_HIGH)
        z = lambda *k: torch.zeros(n, *k, device=device)
        self.cmd, self.act, self.prev, self.qd_prev, self.air, self.ground = z(3), z(12), z(12), z(12), z(2), z(2)
        self.q_bias, self.mount, self.ret = z(12), z(3), z(); self.sums = z(len(task.rewards))
        self.target = self.default.repeat(n, 1); self.arm = self.arm0.repeat(n, 1); self.goal = self.arm.clone()
        i = lambda: torch.zeros(n, device=device, dtype=torch.long)
        self.delay, self.step_n, self.push_at, self.moves = i(), i(), i(), i().bool()
        self.max_steps = int(task.episode/DT); self.push_scale = 1.; self.done_stats = []
        self.setup(m, d, pick, extra)
        self._reset(torch.ones(n, device=device, dtype=torch.bool))
        self.step_n[:] = torch.randint(0, self.max_steps//2, (n,), device=device)

    def setup(self, m, d, pick, extra): pass                  # for robust_env.RobustEnv

    def u(self, lo, hi, *k): return lo + (hi - lo)*torch.rand(self.N, *k, device=self.dev)

    def _commands(self, mask):
        t = self.t; c = torch.stack([self.u(*r) for r in (t.vx, t.vy, t.wz)], 1)
        kind = torch.rand(self.N, device=self.dev)           # mixed, forward/back only, sideways only, turn only
        keep = torch.ones_like(c)
        keep[(kind > .45) & (kind <= .75)] = keep.new_tensor([1., 0, 0])
        keep[(kind > .75) & (kind <= .87)] = keep.new_tensor([0., 1, 0]); keep[kind > .87] = keep.new_tensor([0., 0, 1])
        c = c*keep; c = c*(c.abs() > .05)
        c = c*(torch.rand(self.N, 1, device=self.dev) >= t.stand_fraction)
        self.cmd = torch.where(mask[:, None], c, self.cmd)

    def _reset(self, mask):
        if not mask.any(): return
        m1 = mask[:, None]; put = lambda old, new: old.copy_(torch.where(m1 if old.dim() > 1 else mask, new, old))
        q = self.q0.repeat(self.N, 1); q[:, self.q_adr] += self.u(-.08, .08, 12)
        q[:, 4:6] = self.u(-.025, .025, 2); q[:, 2] += .004
        v = torch.zeros_like(self.qvel); v[:, :2] = self.u(-.15, .15, 2); v[:, 3:6] = self.u(-.2, .2, 3)
        put(self.qpos, q); put(self.qvel, v); put(self.warm, torch.zeros_like(self.warm))
        s = self.sens0.repeat(self.N, 1); s[:, self.s["quat"]] = q[:, 3:7]; put(self.sens, s)
        for x in (self.act, self.prev, self.qd_prev, self.air, self.ground, self.ret, self.sums): put(x, torch.zeros_like(x))
        put(self.target, self.default.repeat(self.N, 1)); put(self.arm, self.arm0.repeat(self.N, 1)); put(self.goal, self.arm0.repeat(self.N, 1))
        put(self.q_bias, self.u(-.035, .035, 12)); put(self.mount, self.u(-.035, .035, 3)); put(self.step_n, torch.zeros_like(self.step_n))
        r = lambda a, b: torch.randint(a, b, (self.N,), device=self.dev)
        put(self.delay, r(0, self.t.max_delay + 1)); put(self.push_at, r(50, 200)); put(self.moves, self.u(0, 1) < self.t.arm_motion)
        self._commands(mask)

    def observe(self):
        S = self.s; n = lambda x, s: x + s*torch.randn_like(x)
        self.q, self.qd = self.qpos[:, self.q_adr], self.qvel[:, self.v_adr]
        self.gyro, self.vel, self.com = self.sens[:, S["gyro"]].clone(), self.sens[:, S["linvel"]].clone(), self.sens[:, S["com"]].clone()
        down = torch.zeros_like(self.gyro); down[:, 2] = -1; self.grav = rot_inv(self.sens[:, S["quat"]], down)
        self.contact = torch.cat([self.sens[:, S["touch_left"]], self.sens[:, S["touch_right"]]], 1) > 1
        dq = self.q - self.default; X = lambda v: v + torch.cross(self.mount, v, dim=1)
        obs = torch.cat([self.cmd, n(X(self.gyro), .08), n(X(self.grav), .02), n(dq + self.q_bias, .01), n(self.qd, .5), self.act], 1)
        critic = torch.cat([self.cmd, self.gyro, self.grav, dq, self.qd, self.act, self.vel, self.contact.float(), self.air,
                            (self.com[:, 2:] - self.h0)*5, self.arm - self.arm0, self.mount*10], 1)
        return torch.nan_to_num(obs, 0, 0, 0).clamp(-100, 100), torch.nan_to_num(critic, 0, 0, 0).clamp(-100, 100)

    def step(self, action):
        self.prev.copy_(self.act); self.act.copy_(action.clamp(-12, 12))
        wanted = self.default + .25*self.act; new = torch.maximum(torch.minimum(wanted, self.high), self.low)
        if self.na:
            c = self.moves & (self.u(0, 1) < .02); g = self.arm_low + (self.arm_high - self.arm_low)*self.u(0, 1, 14)
            self.goal = torch.where(c[:, None], g, self.goal); self.arm += (self.goal - self.arm).clamp(-.05, .05)
            self.ctrl[:, 12:] = self.arm
        p = self.step_n == self.push_at; k = self.push_scale*self.t.push
        self.qvel[:, :2] += p[:, None]*self.u(-k, k, 2)
        self.push_at += p*torch.randint(100, 200, (self.N,), device=self.dev)
        for sub in range(SUB):
            self.ctrl[:, :12] = torch.where((self.delay > sub)[:, None], self.target, new)
            wp.capture_launch(self.graph)
        self.target.copy_(new); self.step_n += 1
        bad = ~torch.isfinite(self.qpos).all(1) | ~torch.isfinite(self.qvel).all(1) | (self.qvel.abs().amax(1) > 80)
        obs, critic = self.observe()
        fell = (self.grav[:, 2] > -.7) | (self.com[:, 2] < .65*self.h0) | bad
        r = self._reward(wanted, fell); over = (self.step_n >= self.max_steps) & ~fell; done = fell | over
        self.ret += r; self._commands((self.step_n % 125 == 0) & ~done)
        final = critic
        if done.any():
            self.done_stats.append(torch.cat([self.ret[done, None], self.step_n[done, None]*DT, fell[done, None].float(), self.sums[done]], 1))
            self._reset(done); o, c = self.observe()
            obs, critic = torch.where(done[:, None], o, obs), torch.where(done[:, None], c, critic)
        return obs, critic, r, fell, over, final

    def _reward(self, wanted, fell):
        S, c, t = self.s, self.cmd, self.t
        moving, con = (c.abs() > .05).any(1), self.contact
        self.air = torch.where(con, 0., self.air + DT); self.ground = torch.where(con, self.ground + DT, 0.)
        single = con.sum(1) == 1; mode = torch.where(con, self.ground, self.air)
        fv = torch.stack([self.sens[:, S["footvel_left"]], self.sens[:, S["footvel_right"]]], 1)
        fh = torch.stack([self.sens[:, S["footpos_left"]][:, 2], self.sens[:, S["footpos_right"]][:, 2]], 1) - self.foot_h0
        tau = 20*(self.target - self.q) - 2*self.qd; acc = (self.qd - self.qd_prev)/DT; self.qd_prev.copy_(self.qd)
        dq = self.q - self.default; clip = torch.clamp
        ank = tau[:, self.ankles].abs()
        R = dict(
            track_lin=torch.exp(-((c[:, :2] - self.vel[:, :2])**2).sum(1)/t.track_width),
            track_yaw=torch.exp(-((c[:, 2] - self.gyro[:, 2])**2)/.0625),
            air_time=mode.amin(1).clamp(0, .4)*single*moving,
            swing_height=((~con)*clip(fh, 0, .04)/.04).sum(1)*moving*single,
            both_feet=(con.all(1) & ~moving).float(), termination=fell/DT,
            lin_vel_z=self.vel[:, 2]**2, ang_vel_xy=(self.gyro[:, :2]**2).sum(1), upright=(self.grav[:, :2]**2).sum(1),
            height=clip(self.h0 - .01 - self.com[:, 2], min=0)**2, action_rate=((self.act - self.prev)**2).sum(1),
            torque=(torch.maximum(torch.minimum(tau, self.limit), -self.limit)**2).sum(1),
            ankle_effort=clip(ank - .6*t.ankle, 0, 4).sum(1),
            saturation=clip(tau.abs() - .85*self.limit, 0, 4).sum(1), joint_acc=(acc**2).clamp(max=1e6).sum(1),
            joint_vel=(self.qd**2).sum(1), target_limits=(clip(self.low - wanted, 0, 1) + clip(wanted - self.high, 0, 1)).sum(1),
            slide=(fv[:, :, :2].norm(dim=2)*con).sum(1), hip=dq[:, [0, 1, 6, 7]].abs().sum(1),
            ankle_roll=dq[:, [5, 11]].abs().sum(1), stuck=(moving & (self.ground.amin(1) > .24)).float(),
            still=dq[:, [2, 3, 4, 8, 9, 10]].abs().sum(1)*~moving)
        x = torch.stack([torch.nan_to_num(R[k]*w*DT, 0, 0, 0).clamp(-12, 5) for k, w in t.rewards.items()], 1)
        self.sums += x
        return x.sum(1)

    def pop_stats(self):
        if not self.done_stats: return {}
        a = torch.cat(self.done_stats); n = len(a); a = a.mean(0).tolist(); self.done_stats = []
        return dict(episodes=n, ret=a[0], seconds=a[1], fall_rate=a[2], **dict(zip(self.t.rewards, a[3:])))
