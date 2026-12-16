"""Pure control guards; no hardware imports. Angles are radians internally."""
from dataclasses import dataclass
import math
import numpy as np


class GuardFault(RuntimeError):
    pass


@dataclass(frozen=True)
class Limits:
    nominal_dt: float = .02
    max_cycle_s: float = .08
    feedback_age_s: float = .10
    initialization_s: float = 5.0
    blend_s: float = 5.0
    init_speed_deg_s: float = 10.0
    policy_speed_deg_s: float = 20.0
    max_tracking_deg: float = 15.0
    initial_tolerance_deg: float = 8.0
    settled_velocity_deg_s: float = 5.0
    settle_s: float = 1.0
    max_proposal_jump_deg: float = 60.0
    max_joint_speed_deg_s: float = 120.0
    max_tilt_deg: float = 35.0

    def validate(self):
        for name, value in vars(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if self.initial_tolerance_deg >= self.max_tracking_deg:
            raise ValueError('Initial tolerance must be smaller than tracking limit')


def vector(value, n, label):
    v = np.asarray(value, dtype=float)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise GuardFault(f'{label}: expected {n} finite values')
    return v


def inverse_gravity(q):
    w,x,y,z = q
    return np.array([2*(w*y-x*z), -2*(y*z+w*x), -(1-2*(x*x+y*y))])


def quat_multiply(a,b):
    w,x,y,z=a; v,i,j,k=b
    return np.array([w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,
                     w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v])


def body_imu(q, gyro_deg_s, mount):
    q=vector(q,4,'IMU quaternion'); norm=np.linalg.norm(q)
    if not .9 <= norm <= 1.1:
        raise GuardFault(f'Invalid IMU quaternion norm {norm:.5f}')
    mount=vector(mount,4,'mount')
    if not np.isclose(np.linalg.norm(mount),1):
        raise GuardFault('Mount quaternion must be normalized')
    g=np.radians(vector(gyro_deg_s,3,'gyro')); u=mount[1:]
    return (quat_multiply(q/norm,mount*np.array([1,-1,-1,-1])),
            g+2*mount[0]*np.cross(u,g)+2*np.cross(u,np.cross(u,g)))


class TargetGuard:
    def __init__(self, initial, lower, upper, names, limits=Limits()):
        limits.validate()
        self.limits=limits; self.names=list(names)
        self.initial=vector(initial,12,'initial').copy()
        self.lower=vector(lower,12,'lower').copy(); self.upper=vector(upper,12,'upper').copy()
        if len(self.names)!=12 or np.any(self.lower>=self.upper):
            raise ValueError('Invalid joint names or bounds')
        self.check_bounds(self.initial,'initial target')
        self.state='DISABLED'; self.last=None; self.last_time=None
        self.start=None; self.started=None; self.settled_since=None
        self.ready=False; self.alpha=0.; self.rate_limited=False

    def fault(self, text):
        self.state='FAULT'; self.ready=False
        raise GuardFault(text)

    def check_bounds(self, q, label, tolerance=0.):
        q=vector(q,12,label)
        bad=np.flatnonzero((q<self.lower-tolerance)|(q>self.upper+tolerance))
        if len(bad):
            i=int(bad[0]); self.fault(f'{label}: {self.names[i]} {math.degrees(q[i]):+.2f} deg outside model bounds '
                                   f'[{math.degrees(self.lower[i]):+.2f}, {math.degrees(self.upper[i]):+.2f}]')

    def check_feedback(self, now, positions, velocities, position_times, velocity_times, q, gyro,
                       quaternion_time, gyro_time):
        p=vector(positions,12,'positions'); v=vector(velocities,12,'velocities')
        stamps=np.r_[vector(position_times,12,'position times'),vector(velocity_times,12,'velocity times'),
                     quaternion_time,gyro_time]
        ages=now-stamps
        if not np.isfinite(ages).all() or np.any(stamps<=0) or np.any(ages<0) or np.any(ages>self.limits.feedback_age_s):
            self.fault(f'Missing/stale feedback: oldest age={float(np.max(ages)):.3f}s')
        self.check_bounds(p,'measured position',math.radians(2))
        if np.max(np.abs(v))>math.radians(self.limits.max_joint_speed_deg_s):
            self.fault('Measured joint speed exceeds test limit')
        q=vector(q,4,'body quaternion'); vector(gyro,3,'body gyro')
        if not np.isclose(np.linalg.norm(q),1,atol=.001): self.fault('Body quaternion not normalized')
        tilt=math.degrees(math.acos(float(np.clip(-inverse_gravity(q)[2],-1,1))))
        if tilt>self.limits.max_tilt_deg: self.fault(f'Body tilt {tilt:.1f} deg exceeds test limit')
        return p,v

    def begin_initial(self, measured, now):
        if self.state!='DISABLED': self.fault('Initial-pose start only allowed from DISABLED')
        self.check_bounds(measured,'initial measured pose')
        self.start=np.asarray(measured,dtype=float).copy(); self.last=self.start.copy()
        self.started=now; self.last_time=now; self.state='INITIALIZING'; self.ready=False
        return self.last.copy()

    def update_ready(self, measured, velocity, now):
        within=(self.state=='HOLD' and np.max(np.abs(measured-self.initial))<=math.radians(self.limits.initial_tolerance_deg)
                and np.max(np.abs(velocity))<=math.radians(self.limits.settled_velocity_deg_s))
        if within:
            if self.settled_since is None: self.settled_since=now
        else: self.settled_since=None
        self.ready=bool(within and now-self.settled_since>=self.limits.settle_s)
        return self.ready

    def begin_policy(self, now):
        if self.state!='HOLD' or not self.ready:
            return False
        self.state='BLENDING'; self.started=now; self.start=self.last.copy(); self.alpha=0.
        return True

    def next_target(self, now, measured, proposal=None):
        if self.state not in ('INITIALIZING','HOLD','BLENDING','POLICY'):
            self.fault(f'Cannot issue a target in state {self.state}')
        p=vector(measured,12,'positions')
        dt=now-self.last_time
        if dt<0 or dt>self.limits.max_cycle_s:
            self.fault(f'Control loop gap {dt:.3f}s exceeds limit')
        # Late iterations never receive a larger target-step budget.
        dt=min(dt,self.limits.nominal_dt)
        if self.state=='INITIALIZING':
            phase=min(1.,max(0.,(now-self.started)/self.limits.initialization_s))
            desired=self.start+(phase*phase*(3-2*phase))*(self.initial-self.start)
            speed=self.limits.init_speed_deg_s
        elif self.state=='HOLD':
            desired=self.initial.copy(); speed=self.limits.init_speed_deg_s
        else:
            raw=vector(proposal,12,'policy proposal')
            self.check_bounds(raw,'policy proposal')  # Reject, do not silently clip to a stop.
            jump=np.abs(raw-self.last)
            if np.max(jump)>math.radians(self.limits.max_proposal_jump_deg):
                i=int(np.argmax(jump)); self.fault(f'Excessive policy proposal jump at {self.names[i]}: {math.degrees(jump[i]):.1f} deg')
            phase=min(1.,max(0.,(now-self.started)/self.limits.blend_s))
            self.alpha=phase*phase*(3-2*phase)
            desired=(1-self.alpha)*self.start+self.alpha*raw
            speed=self.limits.policy_speed_deg_s
            if phase>=1: self.state='POLICY'
        budget=math.radians(speed)*dt
        candidate=self.last+np.clip(desired-self.last,-budget,budget)
        self.rate_limited=bool(np.any(np.abs(desired-self.last)>budget+1e-10))
        self.check_bounds(candidate,'outgoing target')
        error=np.abs(candidate-p)
        if np.max(error)>math.radians(self.limits.max_tracking_deg):
            i=int(np.argmax(error)); self.fault(f'Target/feedback error at {self.names[i]}: {math.degrees(error[i]):.1f} deg')
        self.last=candidate.copy(); self.last_time=now
        if self.state=='INITIALIZING' and np.max(np.abs(self.last-self.initial))<1e-8:
            self.state='HOLD'
        return candidate
