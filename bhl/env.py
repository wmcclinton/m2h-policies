"""Parallel MuJoCo training environment for the 12 leg joints (the hybrid's arms are moved by their own PD).

The policy sees exactly what RlController builds on the robot computer, unscaled and in this order:
    command 3, gyro 3, gravity direction 3, joint position - default 12, joint velocity 12, previous action 12
and outputs 12 actions; target = default + 0.25 * action. Every world has its own latency, friction, payload, gains,
encoder offsets and IMU mounting error, resampled worlds being cheap because MuJoCo steps them in C++ threads.
"""
import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout

HERE = Path(__file__).resolve().parent
PARTS = ("hip_roll", "hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll")
LEG_DEFAULT = np.array([0, 0, -.2, .4, -.3, 0] * 2, np.float32)
ARM_POSE = np.array([0, .15, 0, -.5, 0, 0, 0, 0, -.15, 0, -.5, 0, 0, 0], np.float32)
ARM_LOW = np.array([-1.2, .10, -.4, -1.6, -.5, -.3, -.3, -1.2, -.6, -.4, -1.6, -.5, -.3, -.3], np.float32)
ARM_HIGH = np.array([.4, .60, .4, -.1, .5, .3, .3, .4, -.10, .4, -.1, .5, .3, .3], np.float32)
JOINT_MIRROR = np.array([-1, -1, 1, 1, 1, -1], np.float32)
DT, SIM_DT, SUB = .04, .004, 10

REWARDS = dict(
    track_lin=3.0, track_yaw=1.2, air_time=3.0, swing_height=.5, both_feet=.5,
    termination=-6.0, lin_vel_z=-.5, ang_vel_xy=-.05, upright=-2.0, height=-20.0,
    action_rate=-.02, torque=-2e-3, saturation=-.04, joint_acc=-1e-6, joint_vel=-1e-3, target_limits=-1.5,
    slide=-.15, hip=-.3, ankle_roll=-.2, still=-.6, ankle_effort=-.02, stuck=-1.0)


@dataclass
class Task:
    name: str = "walk"
    robot: str = "legs"
    torque: float = 4.0                  # hips and knees [Nm]
    ankle: float = 3.5                   # ankle pitch and roll [Nm]
    track_width: float = .0625           # velocity error^2 scale; smaller makes slow commands matter
    vx: tuple = (-.3, .5)
    vy: tuple = (-.2, .2)
    wz: tuple = (-.5, .5)
    stand_fraction: float = .15
    push: float = .3                     # m/s, every 4-8 s
    max_delay: int = 10                  # physics steps of 4 ms
    episode: float = 20.0
    arm_motion: float = .5               # fraction of worlds whose arms move
    hip: float | None = None             # hip limit [Nm] if different from the knees
    load_lb: tuple | None = None         # weight on each shoulder [lb], drawn separately; None: the 5 lb plates +-15%
    bare: float = 0.                     # share of robots with nothing on the shoulders
    history: int = 0                     # extra past frames given to the policy
    enc0: float = .07                    # robust task only: encoder error at the start [rad]
    enc_rate: float = .0025              # its drift [rad/s]
    enc_max: float = .12
    imu0: float = .05                    # IMU mounting error [rad]
    slope: float = 0.                    # floor tilt of up to this angle, a different one for every robot [rad]
    strength: tuple = (.9, 1.)           # real motor limit as a fraction of the configured one
    width: float = .15                   # wanted distance between the feet when standing [m]
    com_x: float = -.02                  # standing target: weight this far ahead of the foot centre [m]; the ankle joint is at -.044
    level_down: float = .06              # how much easier the pushes get after a fall
    hang: float = 0.                     # fraction of episodes that start with the trunk held by a harness for 0.5 to 3 s
    ankle_stop: float | None = None      # training only: move the ankle pitch end stop here [rad], so that leaning on it gives no support
    noise: float = 0.                    # robust: heavy random sensor noise, dropouts, spikes, tilt delay and gyro scale, different for every robot; 1 = full
    tidy: bool = False                   # standing with uneven feet does not count as settled
    rewards: dict = field(default_factory=lambda: dict(REWARDS))


def task(name, **kw):
    t = Task(name=name, **kw)
    if name == "stand":
        t.stand_fraction, t.push, t.arm_motion = 1.0, .45, .8
    if name == "step":                   # stand, and take short slow steps when told to move
        t.vx, t.vy, t.wz, t.stand_fraction, t.push, t.track_width = (-.12, .25), (-.1, .1), (-.3, .3), .3, .35, .02
        t.rewards.update(air_time=4.0, swing_height=.4, both_feet=1.0, still=-.8, ankle_effort=-.03, stuck=-2.0)
    if name in ("robust", "robust2"):                 # robust_env.py: one policy that stands and walks with drifting sensors
        t.vx, t.vy, t.wz, t.stand_fraction, t.push, t.track_width = (-.15, .3), (-.1, .1), (-.3, .3), .4, .8, .012
        t.load_lb = (4.7, 10.5)
        t.rewards.update(air_time=4.0, swing_height=.4, both_feet=.6, still=-.3, stuck=-4.0, hip=-.2, action_rate=-.03,
                         ankle_effort=-.1, target_limits=-8.0, termination=-10.0, knee_effort=-.05,
                         centred=1.0, square=1.0, feet_off=-5.0, narrow=-10.0, catch_step=2.0)
    if name == "robust2":                # second round: also sloping floors, weaker motors, harness starts, exact average speed
        t.push, t.load_lb, t.slope, t.strength, t.level_down, t.hang, t.tidy = 1., (4.5, 11.), .035, (.8, 1.), .08, .2, True
        t.rewards.update(square=2.0, still=-.4, track_avg=-8.0, yaw_avg=-2.0, near_limit=-3.0, progress=1.0)
    return t


def training_model(robot="hybrid"):
    """The robot without its visual meshes."""
    spec = mujoco.MjSpec.from_file(str(HERE / "model" / f"{robot}.xml"))
    for g in list(spec.geoms):
        if g.group == 2: spec.delete(g)
    for mesh in list(spec.meshes): spec.delete(mesh)
    spec.option.timestep = SIM_DT
    return spec.compile()


def rotate_inverse(q, v):
    w, u = q[:, :1], q[:, 1:]
    return v*(2*w*w - 1) - 2*w*np.cross(u, v) + 2*u*np.sum(u*v, 1, keepdims=True)


def mirror_obs(o):
    """Left-right reflection of the 45 observations (numpy or torch)."""
    import torch
    j = torch.as_tensor(np.tile(JOINT_MIRROR, 1), device=o.device)
    legs = lambda x: torch.cat([x[..., 6:]*j, x[..., :6]*j], -1)
    s = lambda *v: torch.tensor(v, dtype=o.dtype, device=o.device)
    return torch.cat([o[..., :3]*s(1, -1, -1), o[..., 3:6]*s(-1, 1, -1), o[..., 6:9]*s(1, -1, 1),
                      legs(o[..., 9:21]), legs(o[..., 21:33]), legs(o[..., 33:45])], -1)


def mirror_act(a):
    import torch
    j = torch.as_tensor(JOINT_MIRROR, device=a.device)
    return torch.cat([a[..., 6:]*j, a[..., :6]*j], -1)


class HybridEnv:
    obs_dim, act_dim = 45, 12
    critic_dim = 45 + 3 + 2 + 2 + 1 + 14 + 3
    ankles = [4, 5, 10, 11]

    def __init__(self, task, n=1024, seed=0, threads=8):
        self.t, self.N = task, n
        self.rng = np.random.default_rng(seed)
        m = self.m = training_model(task.robot); self.na = m.nu - 12
        self.nq, self.nv = m.nq, m.nv
        act_joint = m.actuator_trnid[:, 0]
        self.q_adr, self.v_adr = m.jnt_qposadr[act_joint[:12]], m.jnt_dofadr[act_joint[:12]]
        self.arm_q = m.jnt_qposadr[act_joint[12:]]
        self.limit = np.full(12, task.torque, np.float32); self.limit[self.ankles] = task.ankle
        self.low, self.high = m.jnt_range[act_joint[:12]].T.astype(np.float32)
        torso = m.body("torso" if self.na else "base").id; base = m.body("base").id
        loads = [] if self.na else [m.body("weight_left").id, m.body("weight_right").id]
        self.models = []
        u = self.rng.uniform
        for _ in range(n):
            w = copy.copy(m)
            w.geom_friction[:, 0] = u(.4, 1.2)
            extra = u(-.5, 1.5) if self.na else u(-.4, .8); scale = (w.body_mass[torso] + extra)/w.body_mass[torso]
            w.body_mass[torso] *= scale; w.body_inertia[torso] *= scale
            w.body_ipos[torso] += u(-.02, .02, 3); w.body_ipos[base] += u(-.015, .015, 3)*bool(self.na)
            for b in loads:                                   # 5 lb plates, loosely known mass and mounting point
                f = u(.85, 1.15); w.body_mass[b] *= f; w.body_inertia[b] *= f; w.body_pos[b] += u(-.03, .03, 3)
            w.dof_armature[6:] *= u(.6, 2.0); w.dof_frictionloss[6:] *= u(.3, 2.5)
            kp, kd, lim = 20*u(.85, 1.15, 12), 2*u(.8, 1.2, 12), self.limit*u(.9, 1.0)
            k = self.na
            self._pd(w, np.r_[kp, np.full(k, 20.)], np.r_[kd, np.full(k, 1.)], np.r_[lim, np.full(k, 10.)])
            self.models.append(w)
        self.roll = rollout.Rollout(nthread=threads)
        self.datas = [mujoco.MjData(m) for _ in range(threads)]
        self.ns = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        s = lambda k: slice(int(m.sensor(k).adr[0]), int(m.sensor(k).adr[0] + m.sensor(k).dim[0]))
        self.s = {k: s(k) for k in ("quat", "gyro", "linvel", "com", "touch_left", "touch_right", "footpos_left",
                                    "footpos_right", "footvel_left", "footvel_right")}
        # Standing state: feet on the floor in the default pose.
        d = mujoco.MjData(m); d.qpos[self.q_adr] = LEG_DEFAULT; d.qpos[self.arm_q] = ARM_POSE[:self.na]
        mujoco.mj_forward(m, d)
        foot = m.geom("foot_left").id
        d.qpos[2] = -(d.geom_xpos[foot, 2] - np.abs(d.geom_xmat[foot].reshape(3, 3)[2]) @ m.geom_size[foot])
        mujoco.mj_forward(m, d)
        self.q0, self.h0, self.sens0 = d.qpos.copy(), float(d.subtree_com[1, 2]), d.sensordata.copy()
        self.foot_h0 = float(d.geom_xpos[foot, 2])
        N, f = n, np.float32
        self.state = np.zeros((N, self.ns)); self.sens = np.tile(self.sens0, (N, 1))
        self.ctrl = np.zeros((N, SUB, m.nu)); self._so = np.zeros((N, SUB, self.ns)); self._se = np.zeros((N, SUB, m.nsensordata))
        z = lambda *k: np.zeros((N, *k), f)
        self.cmd, self.act, self.prev, self.qd_prev = z(3), z(12), z(12), z(12)
        self.target = np.tile(LEG_DEFAULT, (N, 1)); self.air, self.ground = z(2), z(2)
        self.arm, self.arm_goal = np.tile(ARM_POSE, (N, 1)), np.tile(ARM_POSE, (N, 1))
        self.q_bias, self.mount = z(12), z(3)
        self.delay = np.zeros(N, int); self.step_n = np.zeros(N, int); self.push_at = np.zeros(N, int)
        self.moves = np.zeros(N, bool); self.stats = []; self.ret = z(); self.push_scale = 1.; self.sums = z(len(REWARDS))
        self.max_steps = int(task.episode/DT)
        self._reset(np.arange(N)); self.step_n[:] = self.rng.integers(0, self.max_steps//2, N)

    @staticmethod
    def _pd(m, kp, kd, lim):
        m.actuator_gainprm[:, 0] = kp; m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
        m.actuator_biasprm[:, 1] = -kp; m.actuator_biasprm[:, 2] = -kd
        m.actuator_forcelimited[:] = 1; m.actuator_forcerange[:] = np.c_[-lim, lim]

    def _commands(self, i):
        t, k = self.t, len(i)
        c = np.stack([self.rng.uniform(*r, k) for r in (t.vx, t.vy, t.wz)], 1).astype(np.float32)
        straight = self.rng.random(k) < .35; c[straight, 1:] = 0
        c[np.abs(c) < .06] = 0
        c[self.rng.random(k) < t.stand_fraction] = 0
        self.cmd[i] = c

    def _reset(self, i):
        k, u = len(i), self.rng.uniform
        self.state[i] = 0
        q = np.tile(self.q0, (k, 1)); q[:, self.q_adr] += u(-.08, .08, (k, 12))
        roll, pitch = u(-.05, .05, (2, k)); q[:, 4], q[:, 5] = roll/2, pitch/2; q[:, 2] += .004
        self.arm[i] = ARM_POSE; self.arm_goal[i] = ARM_POSE
        q[:, self.arm_q] = self.arm[i][:, :self.na]
        self.state[np.ix_(i, np.arange(1, 1 + self.nq))] = q
        v = np.zeros((k, self.nv)); v[:, :2] = u(-.15, .15, (k, 2)); v[:, 3:6] = u(-.2, .2, (k, 3))
        self.state[np.ix_(i, np.arange(1 + self.nq, 1 + self.nq + self.nv))] = v
        self.sens[i] = self.sens0
        self.sens[np.ix_(i, np.arange(self.s["quat"].start, self.s["quat"].stop))] = q[:, 3:7]
        self.act[i] = self.prev[i] = 0; self.target[i] = LEG_DEFAULT; self.air[i] = self.ground[i] = 0
        self.qd_prev[i] = 0; self.step_n[i] = 0; self.ret[i] = 0; self.sums[i] = 0
        self.q_bias[i] = u(-.035, .035, (k, 12)); self.mount[i] = u(-.035, .035, (k, 3))
        self.delay[i] = self.rng.integers(0, self.t.max_delay + 1, k)
        self.push_at[i] = self.rng.integers(50, 200, k); self.moves[i] = self.rng.random(k) < self.t.arm_motion
        self._commands(i)

    def observe(self):
        q = self.state[:, 1:1 + self.nq]; v = self.state[:, 1 + self.nq:1 + self.nq + self.nv]
        self.q, self.qd = q[:, self.q_adr].astype(np.float32), v[:, self.v_adr].astype(np.float32)
        quat = self.sens[:, self.s["quat"]]
        self.gyro = self.sens[:, self.s["gyro"]].astype(np.float32)
        self.grav = rotate_inverse(quat, np.tile([0., 0., -1.], (self.N, 1))).astype(np.float32)
        self.vel = self.sens[:, self.s["linvel"]].astype(np.float32)
        n = lambda s, d: self.rng.normal(0, s, (self.N, d)).astype(np.float32)
        gyro, grav = self.gyro + np.cross(self.mount, self.gyro), self.grav + np.cross(self.mount, self.grav)
        obs = np.concatenate([self.cmd, gyro + n(.08, 3), grav + n(.02, 3), self.q - LEG_DEFAULT + self.q_bias + n(.01, 12),
                              self.qd + n(.5, 12), self.act], 1).astype(np.float32)
        clean = np.concatenate([self.cmd, self.gyro, self.grav, self.q - LEG_DEFAULT, self.qd, self.act], 1)
        critic = np.concatenate([clean, self.vel, self.contact(), self.air, (self.com()[:, 2:] - self.h0)*5,
                                 self.arm - ARM_POSE, self.mount*10], 1).astype(np.float32)
        return obs, critic

    def contact(self):
        return (np.stack([self.sens[:, self.s["touch_left"]][:, 0], self.sens[:, self.s["touch_right"]][:, 0]], 1) > 1).astype(np.float32)

    def com(self): return self.sens[:, self.s["com"]]

    def step(self, action):
        rng, N = self.rng, self.N
        self.prev[:] = self.act; self.act[:] = np.clip(action, -12, 12)
        wanted = LEG_DEFAULT + .25*self.act
        new = np.clip(wanted, self.low, self.high)
        late = np.arange(SUB)[None, :] < self.delay[:, None]
        self.ctrl[:, :, :12] = np.where(late[:, :, None], self.target[:, None], new[:, None])
        self.target = new
        change = self.moves & (rng.random(N) < .02)*bool(self.na)
        if change.any(): self.arm_goal[change] = rng.uniform(ARM_LOW, ARM_HIGH, (int(change.sum()), 14))
        self.arm += np.clip(self.arm_goal - self.arm, -.05, .05)          # at most 1.25 rad/s
        self.ctrl[:, :, 12:] = self.arm[:, None, :self.na]
        push = self.step_n == self.push_at
        if push.any():
            k = int(push.sum()); a = 1 + self.nq
            self.state[push, a:a + 2] += self.push_scale*rng.uniform(-self.t.push, self.t.push, (k, 2))
            self.push_at[push] += rng.integers(100, 200, k)
        self.roll.rollout(self.models, self.datas, self.state, self.ctrl, nstep=SUB, state=self._so, sensordata=self._se,
                          skip_checks=True)
        self.state[:] = self._so[:, -1]; self.sens[:] = self._se[:, -1]
        self.step_n += 1
        obs, critic = self.observe()
        bad = ~np.isfinite(self.state).all(1) | (np.abs(self.qd).max(1) > 60)
        fell = (self.grav[:, 2] > -.7) | (self.com()[:, 2] < .65*self.h0) | bad
        reward = self._reward(wanted, fell)
        over = (self.step_n >= self.max_steps) & ~fell
        done = fell | over
        self.ret += reward
        change = (self.step_n % 125 == 0) & ~done
        if change.any(): self._commands(np.flatnonzero(change))
        final = None
        if done.any():
            i = np.flatnonzero(done)
            final = np.nan_to_num(critic, nan=0., posinf=0., neginf=0.)
            for j in i: self.stats.append((self.ret[j], self.step_n[j]*DT, fell[j], *self.sums[j]))
            self._reset(i)
            o, c = self.observe(); obs[i], critic[i] = o[i], c[i]
        return obs, critic, reward, fell, over, final

    def _reward(self, wanted, fell):
        s, c = self.s, self.cmd
        moving = (np.abs(c) > .05).any(1)
        contact = self.contact() > 0
        self.air = np.where(contact, 0, self.air + DT).astype(np.float32)
        self.ground = np.where(contact, self.ground + DT, 0).astype(np.float32)
        single = contact.sum(1) == 1
        in_mode = np.where(contact, self.ground, self.air)
        feet_v = np.stack([self.sens[:, s["footvel_left"]], self.sens[:, s["footvel_right"]]], 1)
        feet_h = np.stack([self.sens[:, s["footpos_left"]][:, 2], self.sens[:, s["footpos_right"]][:, 2]], 1) - self.foot_h0
        # Velocity in the yaw-aligned frame, as the command is defined.
        tau = 20*(self.target - self.q) - 2*self.qd
        acc = (self.qd - self.qd_prev)/DT; self.qd_prev[:] = self.qd
        dq = self.q - LEG_DEFAULT
        e = np.clip
        r = dict(
            track_lin=np.exp(-((c[:, :2] - self.vel[:, :2])**2).sum(1)/self.t.track_width),
            track_yaw=np.exp(-((c[:, 2] - self.gyro[:, 2])**2)/.0625),
            air_time=np.where(single, in_mode.min(1), 0).clip(0, .4)*moving,
            swing_height=(np.where(~contact, e(feet_h, 0, .04)/.04, 0).sum(1))*moving*single,
            both_feet=(contact.all(1) & ~moving).astype(float),
            termination=fell/DT,
            lin_vel_z=self.vel[:, 2]**2, ang_vel_xy=(self.gyro[:, :2]**2).sum(1), upright=(self.grav[:, :2]**2).sum(1),
            height=e(self.h0 - .01 - self.com()[:, 2], 0, None)**2,
            action_rate=((self.act - self.prev)**2).sum(1),
            torque=(e(tau, -self.limit, self.limit)**2).sum(1),
            ankle_effort=e(np.abs(tau[:, self.ankles]) - .7*self.t.ankle, 0, 4).sum(1),
            saturation=e(np.abs(tau) - .85*self.limit, 0, 4).sum(1),
            joint_acc=e(acc**2, 0, 1e6).sum(1), joint_vel=(self.qd**2).sum(1),
            target_limits=(e(self.low - wanted, 0, 1) + e(wanted - self.high, 0, 1)).sum(1),
            slide=(np.linalg.norm(feet_v[:, :, :2], axis=2)*contact).sum(1),
            hip=np.abs(dq[:, [0, 1, 6, 7]]).sum(1), ankle_roll=np.abs(dq[:, [5, 11]]).sum(1),
            stuck=(moving & (self.ground.min(1) > .24)).astype(float),
            still=np.abs(dq[:, [2, 3, 4, 8, 9, 10]]).sum(1)*~moving)
        total = np.zeros(self.N, np.float32)
        for k, (name, w) in enumerate(self.t.rewards.items()):
            x = np.nan_to_num(r[name]*w*DT, nan=0., posinf=0., neginf=0.).clip(-12, 5).astype(np.float32)
            self.sums[:, k] += x; total += x
        return total

    def pop_stats(self):
        if not self.stats: return {}
        a = np.array(self.stats, float).mean(0); n = len(self.stats); self.stats = []
        return dict(episodes=n, ret=a[0], seconds=a[1], fall_rate=a[2], **{k: v for k, v in zip(self.t.rewards, a[3:])})
