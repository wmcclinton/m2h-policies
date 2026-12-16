#!/usr/bin/env python3
"""Run the existing keyboard launcher with policy actuation blocked.
Requires run_locomotion_checked.py beside this file and the corrected Humanoid.
--enable-motors is still required for damping and initial-pose motion.
This does not add sensor freshness protection or certify safe balance.
"""
from pathlib import Path
import runpy
import time
import numpy as np


def install_inspection(Humanoid, State, RlController):
    original_update = RlController.update
    original_step = Humanoid.step
    last_print = [float('-inf')]

    def independent_proposal(self, observations):
        # No policy actions are being applied, so do not accumulate hypothetical history.
        self.prev_actions[:] = 0.0
        try:
            return original_update(self, observations)
        finally:
            self.prev_actions[:] = 0.0

    def hold_and_report(self, actions):
        if self.state == State.RL_RUNNING:
            raise RuntimeError('Policy control is prohibited in inspection mode')
        if self.next_state == State.RL_RUNNING:
            print('BLOCKED: r cannot enable policy control in this inspection mode.', flush=True)
            self.next_state = State.RL_INIT if self.state == State.RL_INIT else State.IDLE
        if self.state == State.RL_INIT and self.init_percentage >= 1.0:
            now = time.monotonic()
            if now-last_print[0] >= 1.0:
                last_print[0] = now
                proposed = np.asarray(actions, dtype=float)
                measured = self.joint_position_measured.copy()
                target = self.rl_init_positions.copy()
                if proposed.shape != target.shape or not np.isfinite(proposed).all():
                    raise RuntimeError('Invalid policy proposal')
                print('\nINITIAL TARGETS HELD; POLICY PROPOSALS ARE NOT SENT.', flush=True)
                print('Interpolation finished; measured errors below show whether joints reached the pose.')
                print('Joint                       measured   initial  proposal  init_err  step_now (degrees)')
                for i, (_, _, name) in enumerate(self.joints):
                    vals = np.degrees([measured[i],target[i],proposed[i],
                                       measured[i]-target[i],proposed[i]-measured[i]])
                    print(f'{name:28s} '+ ' '.join(f'{v:+9.2f}' for v in vals))
                print('init_err=measured-initial; step_now=proposal-measured. q disables torque and exits.', flush=True)
        # Defense in depth: the actuator state machine never receives policy targets.
        return original_step(self, self.rl_init_positions.copy())

    RlController.update = independent_proposal
    Humanoid.step = hold_and_report


def main():
    from berkeley_humanoid_lite_lowlevel.robot.humanoid import Humanoid, State
    from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController
    launcher = Path(__file__).resolve().with_name('run_locomotion_checked.py')
    if not launcher.is_file():
        raise FileNotFoundError(f'Place this script beside {launcher.name} in the repository root')
    install_inspection(Humanoid, State, RlController)
    print('HOLD-AND-INSPECT MODE: i=initial pose; r=BLOCKED; q/x=disable torque and exit.', flush=True)
    print('Powered initial-pose holding requires physical support and motor-power cutoff access.', flush=True)
    # Reuse the installed launcher so only one process owns CAN and serial.
    runpy.run_path(str(launcher), run_name='__main__')


if __name__ == '__main__':
    main()
