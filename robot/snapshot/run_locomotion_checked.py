"""Standing-command launcher. Defaults to an offline configuration check.

Powered mode uses keyboard input and retains the existing controller gains.
This does not add sensor freshness guards or verify physical IMU alignment.
"""
import argparse
import signal
import os
import select
import sys
import termios
import tty
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/policy_biped_50hz.yaml')
    parser.add_argument('--enable-motors', action='store_true')
    args = parser.parse_args()

    from omegaconf import OmegaConf
    from berkeley_humanoid_lite_lowlevel.robot.humanoid import Humanoid
    from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController
    from loop_rate_limiters import RateLimiter
    import numpy as np

    path, offsets = Humanoid.load_calibration()
    cfg = OmegaConf.load(args.config)
    cfg.command_velocity = [0.0, 0.0, 0.0]
    if cfg.num_actions != 12 or cfg.num_joints != 12:
        raise ValueError('This launcher requires the 12-joint biped policy')
    controller = RlController(cfg)
    controller.load_policy()
    print(f'Calibration: {path}; {len(offsets)} offsets')
    if not args.enable_motors:
        print('CHECK PASSED: policy loaded. No CAN or serial opened; no motors enabled.')
        return

    if not sys.stdin.isatty():
        raise RuntimeError('Run powered mode in an interactive terminal')
    from berkeley_humanoid_lite_lowlevel.robot.humanoid import State

    def stop_signal(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_signal)
    robot = Humanoid.__new__(Humanoid)
    terminal_settings = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin.fileno())
        Humanoid.__init__(robot, use_gamepad=False, standing_only=True)
        # Wait for the first plausible attitude before enabling damping.
        deadline = time.monotonic() + 3.0
        while not 0.9 <= np.linalg.norm(robot.imu.quaternion) <= 1.1:
            if time.monotonic() >= deadline:
                raise RuntimeError('No valid IMU attitude received at startup')
            if select.select([sys.stdin], [], [], 0)[0]:
                if os.read(sys.stdin.fileno(), 64).lower().find(b'q') >= 0:
                    return
            time.sleep(0.01)
        rate = RateLimiter(1 / cfg.policy_dt)
        robot.enter_damping()
        obs = robot.reset()
        loops = 0
        print('DAMPING ENABLED. Keys (no Enter): i=initial pose, r=policy, x/q=disable and exit.')
        print('Keep robot supported. Stale-sensor shutdown is not implemented.')
        while True:
            if select.select([sys.stdin], [], [], 0)[0]:
                keys = os.read(sys.stdin.fileno(), 64).decode(errors='ignore').lower()
                if not keys or any(key in keys for key in ('q', 'x', '\x1b')):
                    break
                # Stop wins over all other keys in the same input batch.
                if 'i' in keys and robot.state == State.IDLE and loops >= 10:
                    robot.next_state = State.RL_INIT
                elif 'r' in keys:
                    if robot.state == State.RL_INIT and robot.init_percentage >= 1.0:
                        controller.prev_actions[:] = 0.0
                        robot.next_state = State.RL_RUNNING
                    else:
                        print('First press i and wait for initialization to finish.')
            if not np.isfinite(obs).all():
                raise RuntimeError('Nonfinite observations')
            norm = np.linalg.norm(obs[:4])
            if not 0.9 <= norm <= 1.1:
                raise RuntimeError('Invalid IMU quaternion')
            obs[:4] /= norm
            actions = controller.update(obs)
            if actions.shape != (12,) or not np.isfinite(actions).all():
                raise RuntimeError('Invalid policy targets')
            obs = robot.step(actions)
            loops += 1
            rate.sleep()
    except KeyboardInterrupt:
        print('Stopping.')
    finally:
        try:
            robot.stop()
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, terminal_settings)


if __name__ == '__main__':
    main()
