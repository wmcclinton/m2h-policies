"""Keyboard forward-command trial using the existing filtered guarded launcher.

Place in the BHL repository root. Requires guarded_standing/run_filtered_policy.py
and its existing helpers. Defaults to that launcher's offline check.
No original files, firmware, calibration, gains, or guard limits are edited.
The imported launcher temporarily changes velocity filtering and restores it.
Physical validation has NOT been performed. Use load-bearing support.
"""
from pathlib import Path
import sys
import time


class ForwardCommand:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.active = False
        self.started = None
        self.value = 0.0
        self.last = None

    def activate(self):
        self.active = True
        self.started = None
        self.value = 0.0
        self.last = self.clock()

    def stop(self):
        self.active = False
        self.started = None
        self.value = 0.0

    def keys(self, keys):
        if any(k in keys for k in ('q', 'x', '\x1b')):
            self.stop()
            return keys
        if 's' in keys or ' ' in keys:
            self.started = None
            self.value = 0.0
            print('Velocity command ZERO; policy balance remains active.', flush=True)
        elif 'w' in keys:
            if self.active and self.started is None and self.value == 0.0:
                self.started = self.clock()
                print('Forward pulse requested: ramp to 0.05 m/s, then return to zero.', flush=True)
            else:
                print('w ignored: first activate policy with r, or wait for pulse completion.', flush=True)
        return ''.join(k for k in keys if k not in 'ws ')

    def sample(self):
        now = self.clock()
        dt = 0.0 if self.last is None else max(0.0, min(now-self.last, 0.08))
        self.last = now
        if not self.active:
            self.value = 0.0
            return 0.0
        target = 0.0
        if self.started is not None:
            if now-self.started < 3.0:
                target = 0.05
        # 0.02 m/s per second: 2.5 seconds to reach the target.
        step = 0.02 * dt
        self.value += max(-step, min(step, target-self.value))
        if target == 0.0 and self.value <= 1e-12:
            self.value = 0.0
            self.started = None
        return self.value


def install(base):
    import numpy as np
    command = ForwardCommand()
    OriginalPolicy = base.Policy
    OriginalKeyboard = base.Keyboard
    OriginalGuard = base.TargetGuard

    class WalkingPolicy(OriginalPolicy):
        def propose(self, q, gyro, measured, velocity, previous):
            obs = np.concatenate([
                [command.sample(), 0.0, 0.0], gyro, base.inverse_gravity(q),
                measured-self.default, velocity, previous,
            ]).astype(np.float32)
            base.vector(obs, 45, 'policy observation')
            output = np.asarray(self.session.run(None, {self.key: obs[None, :]})[0])
            if output.shape != (1, 12):
                raise base.GuardFault('Unexpected ONNX output shape')
            raw = base.vector(output[0], 12, 'policy output')
            target = np.clip(raw, self.lower, self.upper)*self.scale+self.default
            return base.vector(target, 12, 'policy target'), obs

    class WalkingKeyboard(OriginalKeyboard):
        def poll(self):
            return command.keys(super().poll())

    class WalkingGuard(OriginalGuard):
        def begin_policy(self, now):
            accepted = super().begin_policy(now)
            if accepted:
                command.activate()
            return accepted

    base.Policy = WalkingPolicy
    base.Keyboard = WalkingKeyboard
    base.TargetGuard = WalkingGuard
    return command


def main():
    root = Path(__file__).resolve().parent
    launcher = root/'guarded_standing'/'run_filtered_policy.py'
    if not launcher.is_file():
        raise SystemExit('Place this file in the BHL repository root next to guarded_standing/.')
    sys.path.insert(0, str(launcher.parent))
    import run_filtered_policy as base
    install(base)
    print('Same filtered guarded launcher and policy; added keys:', flush=True)
    print('i=initial pose; r=policy at zero velocity; w=short forward pulse;', flush=True)
    print('s/Space=zero velocity; q/x/Ctrl+C=exit and attempt torque disable.', flush=True)
    print('Existing 10-second policy timeout and 60-second session timeout remain.', flush=True)
    print('Forward command and resulting actions are recorded in the existing trace.', flush=True)
    base.main()


if __name__ == '__main__':
    main()
