"""One stand-and-walk policy for a robot whose sensors drift: the "robust" task, on the GPU (MuJoCo Warp).

What it adds to gpu_env.GpuEnv (legs model only):
  - encoder error moves the motors too. The motor closes its loop on the same wrong angle the policy reads, so a joint that
    is off by b sits b away from its target. gpu_env only put the error in the observation.
  - encoder error starts anywhere in +-enc0, drifts during the episode and sometimes slips by up to 2 degrees
  - IMU: mounting error, slow tilt drift, gyro bias, white noise, and repeated (stale) readings, as seen in the robot's logs
  - 5 to 10 lb on each shoulder, chosen separately for the two sides
  - every robot has its own push strength (level): up when it survives an episode, down when it falls. Raising it for all at
    once made nearly every episode end in a fall, and the policy stopped stepping
  - harder pushes: sudden velocity changes, and 0.12-0.4 s shoves on the trunk with the same total impulse
  - episodes often start in a staggered stance, and standing pays for bringing the feet back side by side under the weight
  - with t.noise: every robot gets its own mix of jitter (encoders up to 5 degrees, tilt up to 5; each problem in half of the robots), spikes, IMU and leg-bus dropouts of up to
    0.3 s, a delayed tilt reading and a gyro that reads 25% too fast or too slow. 40% of the episodes keep the normal small noise.
    Noise has its own level per robot (rough), changed only by noisy episodes; push and drift levels change only in the others.
    clean() gives the same observation with the normal small noise, for a guide policy to act on (train.py --guide-clean)
  - optional short memory: the last `history` frames, oldest first, as RlController on the robot already stacks them
"""
import mujoco
import numpy as np
import torch
import warp as wp

from env import DT, LEG_DEFAULT, SUB
from gpu_env import GpuEnv, rot_inv

LB = .45359237
HIPS, KNEES = [0, 1, 2, 6, 7, 8], [3, 9]


def sole(m, d, g): return d.geom_xpos[g, 2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g]


def stance_bank(m, q_adr, rng, com_x, n=1500):
    """Standing poses with the feet apart, staggered or turned; both soles within 1 cm of the floor."""
    d = mujoco.MjData(m); feet = [m.geom("foot_left").id, m.geom("foot_right").id]; out = []
    while len(out) < n:
        q = LEG_DEFAULT.astype(float).copy()
        for s, sign in ((0, 1), (6, -1)):
            q[s] = sign*rng.uniform(-.05, .22); q[s+1] = sign*rng.uniform(-.2, .2)
            q[s+2] = rng.uniform(-.55, .15); q[s+3] = rng.uniform(.15, .75)
            q[s+4] = np.clip(-.05 - q[s+2] - q[s+3] + rng.uniform(-.03, .03), -.7, .7); q[s+5] = np.clip(-q[s], -.25, .25)
        d.qpos[:] = 0; d.qpos[3] = 1; d.qpos[q_adr] = q; mujoco.mj_kinematics(m, d)
        h = [sole(m, d, g) for g in feet]
        if abs(h[0] - h[1]) > .006: continue
        mujoco.mj_comPos(m, d); L, R = (d.geom_xpos[g, :2] for g in feet); mid, gap = d.subtree_com[1, :2] - (L + R)/2, L - R
        if abs(mid[0] - com_x) > .025 or abs(mid[1]) > .02 or abs(gap[0]) > .12 or not .09 < gap[1] < .24: continue   # must be recoverable
        d.qpos[2] = -min(h) + .003; out.append(d.qpos.copy())
    return np.array(out)


class RobustEnv(GpuEnv):
    def setup(self, m, d, pick, extra):
        t, N, dev = self.t, self.N, self.dev
        self.H = t.history; self.obs_dim = 45*(self.H + 1); self.critic_dim = 70 + 12 + 2 + 3 + 4 + 3 + 4*bool(t.slope)
        g = lambda x: torch.as_tensor(np.asarray(x), device=dev, dtype=torch.float32)
        self.h0 = g(np.array(extra["h0"])[pick] + self.foot_h0)[:, None]; self.load = g(np.array(extra["load"])[pick])
        self.mass = g(np.array(extra["mass"])[pick])
        z = lambda *k: torch.zeros(N, *k, device=dev)
        self.enc_rate, self.imu_walk, self.gyro_bias, self.force = z(12), z(3), z(3), z(3)
        self.force_left = torch.zeros(N, device=dev, dtype=torch.long)
        self.old_imu, self.frame, self.hbuf = z(6), z(45), z(self.H, 45)
        self.level, self.drift = torch.full((N,), .25, device=dev), torch.full((N,), .5, device=dev)
        self.older = self.target.clone()
        self.since, self.held = torch.zeros(N, device=dev, dtype=torch.long), torch.zeros(N, device=dev, dtype=torch.long)
        self.avg, self.old_cmd, self.hold = z(3), z(3), z(7); self.hold_left = torch.zeros(N, device=dev, dtype=torch.long)
        self.sev, self.gain, self.lag, self.tilt_lp, self.old_enc, self.drop = z(6), torch.ones(N, 1, device=dev), z(1), z(3), z(24), z(3)
        self.rough, self.noisy, self.cbuf, self.cframe = torch.full((N,), .4, device=dev), torch.zeros(N, dtype=torch.bool, device=dev), z(self.H, 45), z(45)
        self.base = m.body("base").id; self.xfrc = wp.to_torch(self.D.xfrc_applied)
        self.bank = g(stance_bank(m, m.jnt_qposadr[m.actuator_trnid[:, 0][:12]], np.random.default_rng(0), t.com_x))

    def _reset(self, mask):
        if not mask.any(): return
        super()._reset(mask)
        t, N = self.t, self.N
        if t.noise: self.noisy = torch.where(mask, self.u(0, 1) < .6, self.noisy)
        s = (self.drift*torch.where(self.noisy, .7, 1.))[:, None]; self.since.masked_fill_(mask, 10**6)
        put = lambda old, new: old.copy_(torch.where(mask.view(-1, *[1]*(old.dim() - 1)), new, old))
        # Start nearly still: heavy robots that began tipping were lost whatever the policy did, and hid what the pushes taught.
        calm = self.q0.repeat(N, 1); calm[:, self.q_adr] += self.u(-.04, .04, 12); calm[:, 4:6] = self.u(-.01, .01, 2); calm[:, 2] += .003
        put(self.qpos, calm); put(self.qvel, .25*self.qvel)
        self.sens[:, self.s["quat"]] = torch.where(mask[:, None], calm[:, 3:7], self.sens[:, self.s["quat"]])
        # half of the episodes start staggered
        stag = mask & (self.u(0, 1) < .5); q = self.bank[torch.randint(0, len(self.bank), (N,), device=self.dev)].clone()
        self.qpos.copy_(torch.where(stag[:, None], q, self.qpos))
        self.sens[:, self.s["quat"]] = torch.where(stag[:, None], q[:, 3:7], self.sens[:, self.s["quat"]])
        hang = mask & (self.u(0, 1) < t.hang)                         # feet from 2 cm above the floor to just touching it
        self.qpos[:, 2] += self.u(-.005, .02)*hang; put(self.hold, self.qpos[:, :7].clone())
        put(self.hold_left, hang*torch.randint(12, 75, (N,), device=self.dev))
        put(self.q_bias, s*self.u(-t.enc0, t.enc0, 12)); put(self.enc_rate, s*self.u(-t.enc_rate, t.enc_rate, 12))
        start = self.qpos[:, self.q_adr] + self.q_bias       # what the encoders read; the motors start by holding it
        put(self.target, start); put(self.older, start)
        put(self.mount, s*self.u(-t.imu0, t.imu0, 3)); put(self.gyro_bias, self.u(-.04, .04, 3))
        if t.noise:                                                   # severities: encoder, joint speed, gyro, tilt, spikes, dropouts
            put(self.sev, t.noise*self.u(0, 1, 6)*(self.u(0, 1, 6) < .5)*(self.noisy*self.rough)[:, None]); put(self.gain, 1 + t.noise*self.u(-.25, .25, 1))
            put(self.lag, t.noise*self.u(0, .8, 1)*(self.noisy*(self.u(0, 1) < .6))[:, None])
            for x in (self.tilt_lp, self.old_enc, self.drop): put(x, torch.zeros_like(x))
        for x in (self.avg, self.held, self.imu_walk, self.force, self.force_left, self.old_imu): put(x, torch.zeros_like(x))

    def observe(self):
        S = self.s; n = lambda x, s: x + s*torch.randn_like(x)
        self.q, self.qd = self.qpos[:, self.q_adr], self.qvel[:, self.v_adr]
        self.gyro, self.vel, self.com = self.sens[:, S["gyro"]].clone(), self.sens[:, S["linvel"]].clone(), self.sens[:, S["com"]].clone()
        quat = self.sens[:, S["quat"]]; self.grav = rot_inv(quat, self.down)
        self.contact = torch.cat([self.sens[:, S["touch_left"]], self.sens[:, S["touch_right"]]], 1) > 1
        tilt = self.mount + self.imu_walk; X = lambda v: v + torch.cross(tilt, v, dim=1)
        tilted, sd = X(self.grav), self._noise()
        if self.t.noise: self.tilt_lp = tilted = torch.where(self.tilt_lp.abs().sum(1, keepdim=True) > 0, self.lag*self.tilt_lp + (1 - self.lag)*tilted, tilted)
        imu = torch.cat([n(self.gain*X(self.gyro) + self.gyro_bias, sd[2]), n(tilted, sd[3])], 1)
        stale = ((self.u(0, 1) < .12) | (self.drop[:, 0] > 0)) & (self.old_imu.abs().sum(1) > 0)
        self.old_imu = imu = torch.where(stale[:, None], self.old_imu, imu)
        dq = self.q - self.default; self.feet()
        enc = torch.cat([n(dq + self.q_bias, sd[0]), n(self.qd, sd[1])], 1)
        if self.t.noise:
            spike = torch.rand_like(dq) < .01*self.sev[:, 4:5]; enc[:, :12] += spike*self.u(-.35, .35, 12)
            frozen = (self.drop[:, 1:] > 0).repeat_interleave(6, 1).repeat(1, 2) & (self.old_enc.abs().sum(1, keepdim=True) > 0)     # a leg's bus goes quiet
            self.old_enc = enc = torch.where(frozen, self.old_enc, enc)
            self.cframe = torch.cat([self.cmd, n(X(self.gyro) + self.gyro_bias, .1), n(X(self.grav), .02), n(dq + self.q_bias, .006), n(self.qd, .5), self.act], 1).clamp(-100, 100)
        frame = torch.cat([self.cmd, imu, enc, self.act], 1)
        critic = torch.cat([self.cmd, self.gyro, self.grav, dq, self.qd, self.act, self.vel, self.contact.float(), self.air,
                            (self.com[:, 2:] - self.h0)*5, torch.zeros_like(self.arm), tilt*10, self.q_bias*10, self.load/5 - 1.5,
                            self.gyro_bias*10, self.mid*10, self.gap*10, self.force/50] + ([self.down[:, :2]*10, (self.cmd - self.avg)[:, :2]*5] if self.t.slope else []), 1)
        self.frame = torch.nan_to_num(frame, 0, 0, 0).clamp(-100, 100)
        return self.stack(), torch.nan_to_num(critic, 0, 0, 0).clamp(-100, 100)

    def _noise(self):
        """Standard deviations: joint angle, joint speed, gyro, gravity direction."""
        s = self.sev[:, :4, None].unbind(1)
        return .006 + .09*s[0], .5 + 2*s[1], .1 + .45*s[2], .02 + .08*s[3]

    def clean(self): return torch.cat([self.cbuf.reshape(self.N, -1), self.cframe], 1)

    def stack(self): return torch.cat([self.hbuf.reshape(self.N, -1), self.frame], 1) if self.H else self.frame

    def feet(self):
        """mid: weight relative to the middle of the feet; gap: left foot relative to right. Both in the heading frame."""
        S = self.s; w, x, y, z = self.sens[:, S["quat"]].unbind(1)
        yaw = torch.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)); c, s = torch.cos(yaw), torch.sin(yaw)
        turn = lambda v: torch.stack([c*v[:, 0] + s*v[:, 1], -s*v[:, 0] + c*v[:, 1]], 1)
        L, R = self.sens[:, S["footpos_left"]][:, :2], self.sens[:, S["footpos_right"]][:, :2]
        self.mid, self.gap = turn(self.com[:, :2] + self.h0*self.down[:, :2] - (L + R)/2), turn(L - R)

    def _pushes(self):
        t = self.t; due = self.step_n == self.push_at; P = self.level*self.push_scale*t.push*torch.where(self.noisy, .7, 1.)
        a, size, kind = self.u(0, 2*np.pi), P*self.u(.3, 1.2), self.u(0, 1)
        self.since = torch.where(due, 0, self.since + 1)
        dv = torch.stack([torch.cos(a), torch.sin(a)], 1)*size[:, None]
        hit, shove = due & (kind < .5), due & (kind >= .5)
        self.qvel[:, :2] += hit[:, None]*dv
        n = torch.randint(3, 11, (self.N,), device=self.dev)
        f = torch.zeros_like(self.force); f[:, :2] = dv*self.mass[:, None]/(n*DT)[:, None]
        self.force = torch.where(shove[:, None], f, self.force); self.force_left = torch.where(shove, n, self.force_left)
        live = (self.force_left > 0)[:, None]; self.force = self.force*live; self.force_left = (self.force_left - 1).clamp(min=0)
        self.xfrc[:, self.base, :3] = self.force                       # at shoulder height: 8 cm above the trunk's centre
        self.xfrc[:, self.base, 3] = -.08*self.force[:, 1]; self.xfrc[:, self.base, 4] = .08*self.force[:, 0]; self.xfrc[:, self.base, 5] = 0
        self.push_at += due*torch.randint(60, 160, (self.N,), device=self.dev)

    def _harness(self):
        """Force and torque of a stiff spring that holds the trunk where the episode began (it starts upright)."""
        q = self.qpos[:, 3:7]; w, u = q[:, :1], q[:, 1:]; v = self.qvel[:, 3:6]
        spin = v + 2*torch.cross(u, torch.cross(u, v, dim=1) + w*v, dim=1)                   # free joints keep it in the body frame
        return torch.cat([4000*(self.hold[:, :3] - self.qpos[:, :3]) - 300*self.qvel[:, :3], -600*u*torch.sign(w) - 20*spin], 1)

    def step(self, action):
        t = self.t
        if self.H: self.hbuf = torch.cat([self.hbuf[:, 1:], self.frame[:, None]], 1)
        if t.noise: self.cbuf = torch.cat([self.cbuf[:, 1:], self.cframe[:, None]], 1)
        self.prev.copy_(self.act); self.act.copy_(action.clamp(-12, 12))
        wanted = self.default + .25*self.act; new = torch.maximum(torch.minimum(wanted, self.high), self.low)
        slip = (torch.rand_like(self.q_bias) < 2e-4)*self.u(-.035, .035, 12)*self.drift[:, None]
        self.q_bias.copy_((self.q_bias + self.enc_rate*DT + slip).clamp(-t.enc_max, t.enc_max))
        self.imu_walk = (self.imu_walk + .004*torch.randn_like(self.imu_walk)).clamp(-.04, .04)
        if t.noise:                                                   # dropouts: IMU, left leg, right leg; 1 to 7 readings long
            self.drop = (self.drop - 1).clamp(min=0); new_drop = torch.rand_like(self.drop) < .008*self.sev[:, 5:6]
            self.drop = torch.where(new_drop & (self.drop == 0), torch.randint_like(self.drop, 1, 8), self.drop)
        self._pushes(); tied = (self.hold_left > 0)[:, None]; self.hold_left = (self.hold_left - 1).clamp(min=0); anyone = bool(tied.any())
        push = self.xfrc[:, self.base].clone()
        for sub in range(SUB):
            if anyone: self.xfrc[:, self.base] = torch.where(tied, self._harness(), push)
            # the motor compares its target with the drifted encoder
            late = torch.where((self.delay > sub + SUB)[:, None], self.older, self.target)      # delays over one step still use the target before last
            self.ctrl[:, :12] = torch.where((self.delay > sub)[:, None], late, new) - self.q_bias
            wp.capture_launch(self.graph)
        self.older.copy_(self.target); self.target.copy_(new); self.step_n += 1
        bad = ~torch.isfinite(self.qpos).all(1) | ~torch.isfinite(self.qvel).all(1) | (self.qvel.abs().amax(1) > 80)
        obs, critic = self.observe()
        fell = (self.grav[:, 2] > -.7) | (self.com[:, 2] < .65*self.h0[:, 0]) | bad
        r = self._reward(wanted, fell); over = (self.step_n >= self.max_steps) & ~fell; done = fell | over
        self.ret += r; self._commands((self.step_n % 125 == 0) & ~done)
        final = critic
        if done.any():
            self.done_stats.append(torch.cat([self.ret[done, None], self.step_n[done, None]*DT, fell[done, None].float(), self.sums[done]], 1))
            pushed = self.since < 75                                  # fell within 3 s of a push: too hard. Other falls: too much drift
            calm = ~self.noisy; self.rough = (self.rough + self.noisy*(.03*over - .025*fell)).clamp(.2, 1)
            self.level = (self.level + calm*(.04*over - t.level_down*(fell & pushed))).clamp(.1, 1)
            self.drift = (self.drift + calm*(.03*over - .04*(fell & ~pushed))).clamp(.2, 1)
            keep = self.frame, self.old_imu, self.tilt_lp, self.old_enc, self.cframe
            self._reset(done); _, c = self.observe(); m = done[:, None]
            self.frame = torch.where(m, self.frame, keep[0]); self.old_imu = torch.where(m, self.old_imu, keep[1])
            self.tilt_lp = torch.where(m, self.tilt_lp, keep[2]); self.old_enc = torch.where(m, self.old_enc, keep[3]); self.cframe = torch.where(m, self.cframe, keep[4])
            if self.H:                                                # on the robot the memory is already full of still frames
                past = self.frame[:, None].repeat(1, self.H, 1); past[:, :, 33:] = .6*torch.randn_like(past[:, :, 33:])
                past = past*(self.u(0, 1) < .7)[:, None, None]; self.hbuf = torch.where(done[:, None, None], past, self.hbuf)
                if t.noise: self.cbuf = torch.where(done[:, None, None], past, self.cbuf)
            obs, critic = self.stack(), torch.where(m, c, critic)
        return obs, critic, r, fell, over, final

    def _reward(self, wanted, fell):
        S, c, t = self.s, self.cmd, self.t; clip = torch.clamp
        moving, con = (c.abs() > .05).any(1), self.contact; idle = ~moving
        self.air = torch.where(con, 0., self.air + DT); self.ground = torch.where(con, self.ground + DT, 0.)
        single = con.sum(1) == 1; mode = torch.where(con, self.ground, self.air)
        fv = torch.stack([self.sens[:, S["footvel_left"]], self.sens[:, S["footvel_right"]]], 1)
        fh = torch.stack([self.sens[:, S["footpos_left"]][:, 2], self.sens[:, S["footpos_right"]][:, 2]], 1) - self.foot_h0
        tau = 20*(self.target - self.q - self.q_bias) - 2*self.qd
        acc = (self.qd - self.qd_prev)/DT; self.qd_prev.copy_(self.qd); dq = self.q - self.default
        aim = self.mid + self.vel[:, :2]*(self.h0/9.81).sqrt()         # where the body is heading: the feet belong under that point
        ex, ey, gx, gy = aim[:, 0] - t.com_x, aim[:, 1], self.gap[:, 0], self.gap[:, 1] - t.width
        off = (ex**2 + ey**2 + 1e-8).sqrt(); catch = idle & (off > .06); settled = idle & ~catch    # off balance: step, do not stand
        if t.tidy: settled = settled & ((gx**2 + gy**2).sqrt() < .04)  # feet apart: stepping to tidy them up costs nothing
        same = (c == self.old_cmd).all(1); self.held = torch.where(same, self.held + 1, 0); self.old_cmd.copy_(c)
        now = torch.cat([self.vel[:, :2], self.gyro[:, 2:]], 1); self.avg += (now - self.avg)*DT/.8        # mean over about two steps
        slow = (c - self.avg).abs()*((self.held > 40) & (self.since > 50))[:, None]
        edge = .12                                                     # 7 degrees: keep off the end stops, which carry weight for free in simulation
        R = dict(
            track_lin=torch.exp(-((c[:, :2] - self.vel[:, :2])**2).sum(1)/t.track_width),
            track_yaw=torch.exp(-((c[:, 2] - self.gyro[:, 2])**2)/.0625),
            air_time=mode.amin(1).clamp(0, .4)*single*moving,
            swing_height=((~con)*clip(fh, 0, .04)/.04).sum(1)*moving*single,
            both_feet=(con.all(1) & settled).float(), termination=fell/DT,
            lin_vel_z=self.vel[:, 2]**2, ang_vel_xy=(self.gyro[:, :2]**2).sum(1), upright=(self.grav[:, :2]**2).sum(1),
            height=clip(self.h0[:, 0] - .015 - self.com[:, 2], min=0)**2, action_rate=((self.act - self.prev)**2).sum(1),
            torque=(torch.maximum(torch.minimum(tau, self.limit), -self.limit)**2).sum(1),
            ankle_effort=clip(tau[:, self.ankles].abs() - .6*t.ankle, 0, 4).sum(1),
            knee_effort=clip(tau[:, KNEES].abs() - .65*t.torque, 0, 4).sum(1),
            saturation=clip(tau.abs() - .85*self.limit, 0, 4).sum(1), joint_acc=(acc**2).clamp(max=1e6).sum(1),
            joint_vel=(self.qd**2).sum(1), target_limits=(clip(self.low - wanted, 0, 1) + clip(wanted - self.high, 0, 1)).sum(1),
            slide=(fv[:, :, :2].norm(dim=2)*con).sum(1), hip=dq[:, [0, 1, 6, 7]].abs().sum(1)*~catch,
            ankle_roll=dq[:, [5, 11]].abs().sum(1), stuck=(moving & (self.ground.amin(1) > .24)).float(),
            still=dq[:, [2, 3, 4, 8, 9, 10]].abs().sum(1)*settled,
            catch_step=((~con)*clip(fh, 0, .03)/.03).sum(1)*single*catch,
            centred=torch.exp(-(ex**2 + ey**2)/.03**2)*idle, square=torch.exp(-(gx**2 + gy**2)/.035**2)*idle,
            feet_off=(off + (gx**2 + gy**2 + 1e-8).sqrt()).clamp(max=.4)*idle,
            narrow=clip(.11 - self.gap[:, 1], 0, .1),
            quiet=(((self.act - self.prev)**2).sum(1) + 2*(self.gyro**2).sum(1))*settled*(self.since > 50),      # standing undisturbed: do not move
            progress=((self.vel[:, :2]*c[:, :2]).sum(1)/(c[:, :2]**2).sum(1).clamp(min=.0025)).clamp(-1, 1)*(c[:, :2].norm(dim=1) > .05),     # share of the wanted speed reached
            track_avg=slow[:, :2].sum(1).clamp(max=.4), yaw_avg=slow[:, 2].clamp(max=.5),
            near_limit=(clip(self.low + edge - self.q, 0, 1) + clip(self.q - self.high + edge, 0, 1)).sum(1))
        x = torch.stack([torch.nan_to_num(R[k]*w*DT, 0, 0, 0).clamp(-12, 5) for k, w in t.rewards.items()], 1)
        self.sums += x
        return x.sum(1)

    def pop_stats(self):
        s = super().pop_stats()
        walk = (self.cmd.abs() > .05).any(1); stop = ((self.q < self.low + .05) | (self.q > self.high - .05)).any(1).float()
        if s: s.update(stop_walk=stop[walk].mean().item(), stop_stand=stop[~walk].mean().item(), knee_walk=self.q[walk][:, KNEES].mean().item())
        if s: s.update(rough=self.rough.mean().item(), drift=self.drift.mean().item(), level=self.level.mean().item(), level_light=self.level[self.load.sum(1) < 13].mean().item(), level_heavy=self.level[self.load.sum(1) > 17].mean().item())
        return s
