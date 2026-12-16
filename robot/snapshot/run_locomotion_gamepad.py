"""Gamepad forward-command trial. Defaults to an offline configuration check.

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
from pathlib import Path

# This is a copy of the uploaded standing launcher, with gamepad commands.
# No firmware/filter writes are added. Existing Humanoid calibration is retained.
# This is not a hardware-certified controller: blocking CAN and the original
# Humanoid/IMU freshness limitations remain. Keep independent power cutoff.


def forward_command(raw, previous, dt):
    import math
    if not math.isfinite(raw):
        raise RuntimeError('Nonfinite gamepad command')
    target = 0.3 * max(0.0, min(1.0, raw)) if raw > 0.10 else 0.0
    # Neutral returns to zero immediately; forward input ramps up.
    if target == 0.0:
        return 0.0
    # 0.15 m/s per second: full 0.3 m/s in ~2 s (the policy barely steps below ~0.3).
    step = 0.15 * max(0.0, min(dt, 0.08))
    return previous + max(-step, min(step, target-previous))


def check_targets(target, lower, upper, names):
    import numpy as np
    bad = np.flatnonzero((target < lower) | (target > upper))
    if len(bad):
        i = int(bad[0])
        raise RuntimeError(f'{names[i]} target {np.degrees(target[i]):+.2f} deg '
                           f'outside [{np.degrees(lower[i]):+.2f}, '
                           f'{np.degrees(upper[i]):+.2f}] deg')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/policy_biped_50hz.yaml')
    parser.add_argument('--enable-motors', action='store_true')
    parser.add_argument('--gamepad-test', action='store_true')
    parser.add_argument('--model', default='source/berkeley_humanoid_lite_assets/data/robots/berkeley_humanoid/berkeley_humanoid_lite/mjcf/berkeley_humanoid_lite_biped.xml')
    # Optional one-way state stream to view_robot_live.py; never read back.
    parser.add_argument('--viz-host', default=None, help='IP of the PC running view_robot_live.py')
    parser.add_argument('--viz-port', type=int, default=11000)
    # Automatic walk: after A+RB, stand, walk forward at a fixed speed, then stand.
    # The stick is ignored; X / sticks / q still stop as usual.
    parser.add_argument('--auto-walk', type=float, default=0.0, help='forward speed [m/s], 0 = off (max 0.3)')
    parser.add_argument('--auto-stand', type=float, default=5.0, help='seconds standing before walking')
    parser.add_argument('--auto-duration', type=float, default=10.0, help='seconds of walking (max 300)')
    args = parser.parse_args()
    if not 0.0 <= args.auto_walk <= 0.3:
        parser.error('--auto-walk must be between 0 and 0.3 m/s')
    if not (0.0 <= args.auto_stand and 0.0 < args.auto_duration <= 300.0):
        parser.error('--auto-stand must be >= 0 and --auto-duration in (0, 300] s')
    # Hard cap on walking commands after the first forward command: 30 s with the
    # stick, the requested duration (+1 s margin) in auto mode.
    walk_limit = args.auto_duration + 1.0 if args.auto_walk else 30.0

    from berkeley_humanoid_lite_lowlevel.policy.gamepad import Se2Gamepad
    import threading

    class InputPad(Se2Gamepad):
        def __init__(self):
            super().__init__()
            self.last_event = None
            self.failure = None
            self.snapshot_lock = threading.Lock()
        def advance(self):
            from inputs import get_gamepad
            events = get_gamepad()
            with self.snapshot_lock:
                for event in events:
                    self._states[event.code] = event.state
                self._update_command_buffer()
                self.last_event = time.monotonic()
        def run_forever(self):
            try:
                super().run_forever()
            except Exception as exc:
                self.failure = str(exc)
        def run(self):
            self._run_forever_thread = threading.Thread(target=self.run_forever, daemon=True)
            self._run_forever_thread.start()
        def snapshot(self):
            if self.failure or not self._run_forever_thread.is_alive():
                raise RuntimeError('Gamepad input stopped: '+str(self.failure))
            with self.snapshot_lock:
                return dict(self.commands), self.last_event

    if args.gamepad_test:
        if args.enable_motors:
            raise ValueError('Choose gamepad test or motors, not both')
        pad = InputPad(); pad.run()
        try:
            while True:
                commands, stamp = pad.snapshot()
                print(commands, flush=True)
                time.sleep(0.25)
        except KeyboardInterrupt:
            pass
        finally:
            pad.stop()
        return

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
    # Reuse the existing mesh-path loader; do not change joint ranges.
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'guarded_standing'))
    from guard_model import load_model
    import mujoco
    model = load_model(Path(args.model).resolve())
    lower, upper = [], []
    for name in cfg.joints:
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j < 0 or not model.jnt_limited[j]:
            raise ValueError(f'Missing/ unlimited model joint: {name}')
        lower.append(model.jnt_range[j, 0]); upper.append(model.jnt_range[j, 1])
    lower, upper = np.array(lower), np.array(upper)
    if not np.isfinite(np.r_[lower, upper]).all() or np.any(lower >= upper):
        raise ValueError('Invalid model limits')
    check_targets(np.asarray(cfg.default_joint_positions), lower, upper, cfg.joints)
    print(f'Calibration: {path}; {len(offsets)} offsets')
    if not args.enable_motors:
        print('CHECK PASSED: policy loaded. No CAN or serial opened; no motors enabled.')
        return

    if not sys.stdin.isatty():
        raise RuntimeError('Run powered mode in an interactive terminal')
    from berkeley_humanoid_lite_lowlevel.robot.humanoid import State
    import berkeley_humanoid_lite_lowlevel.recoil as recoil

    def stop_signal(signum, frame):
        raise KeyboardInterrupt

    for name in ('SIGTERM', 'SIGHUP', 'SIGTSTP'):
        signal.signal(getattr(signal, name), stop_signal)

    viz = None
    if args.viz_host:
        import socket
        viz = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        viz.setblocking(False)
        print(f'Streaming robot state to {args.viz_host}:{args.viz_port}')

    def send_viz(obs, state):
        if viz is None:
            return
        packet = np.array(obs, dtype=np.float32)
        packet[31] = state
        try:
            viz.sendto(packet.tobytes(), (args.viz_host, args.viz_port))
        except OSError:
            pass  # display only; never affects control

    robot = Humanoid.__new__(Humanoid)
    pad = InputPad()
    pad.run()
    terminal_settings = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin.fileno())
        # Humanoid always starts its own Se2Gamepad; a second reader would split
        # gamepad events with InputPad (a stop press could be lost). Give it a
        # stand-in reporting mode 0, so only this launcher sets next_state.
        import berkeley_humanoid_lite_lowlevel.robot.humanoid as humanoid_module

        class NoGamepad:
            commands = {'mode_switch': 0, 'velocity_x': 0.0, 'velocity_y': 0.0, 'velocity_yaw': 0.0}
            def run(self):
                pass
            def stop(self):
                pass

        humanoid_module.Se2Gamepad = NoGamepad
        Humanoid.__init__(robot)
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
        # Require a live gamepad event before any motor enabling.
        print('Press and release the verified stop button to confirm input.', flush=True)
        input_deadline = time.monotonic()+15.0
        saw_stop = False
        while True:
            commands, stamp = pad.snapshot()
            if commands['mode_switch'] == 1:
                saw_stop = True
            if saw_stop and commands['mode_switch'] == 0 and stamp is not None:
                break
            if time.monotonic() > input_deadline:
                raise RuntimeError('Gamepad startup check timed out')
            if select.select([sys.stdin], [], [], 0)[0]:
                if any(k in os.read(sys.stdin.fileno(), 64).lower() for k in (b'q', b'x')):
                    return
            time.sleep(0.02)
        robot.enter_damping()
        obs = robot.reset()
        loops = 0
        print('Gamepad: A+LB=initial pose; A+RB=policy; verified stop button=exit.')
        print('Forward axis: maximum 0.3 m/s, ramped; sideways/turning disabled.')
        print('Keyboard q/x/Escape removes torque and exits. After 30 seconds, walking commands stop; policy stays active.')
        session_start = time.monotonic()
        policy_start = None
        clamped_steps = 0
        rl_start = None
        auto_phase = None
        worst_clamp = np.zeros(len(cfg.joints))
        walking_finished = False
        last_cycle = time.monotonic()
        last_mode = 0
        forward = 0.0
        print('Keep robot supported. Stale-sensor shutdown is not implemented.')
        while True:
            now = time.monotonic()
            dt = now-last_cycle
            last_cycle = now
            if dt > 0.08:
                raise RuntimeError('Control loop gap exceeded 80 ms')
            if policy_start is not None and not walking_finished and now-policy_start >= walk_limit:
                walking_finished = True
                forward = 0.0
                print('Walking interval complete; zero velocity commanded; policy remains active.')
            commands, stamp = pad.snapshot()
            mode = commands['mode_switch']
            if mode == 1:
                print('Gamepad stop requested.')
                break
            if stamp is None:
                raise RuntimeError('No gamepad events')
            # Stale-stick guard is for stick driving only; auto mode needs no input.
            active_command_enabled = robot.state == State.RL_RUNNING and not walking_finished and not args.auto_walk
            # No automatic continuation with stale nonzero stick commands.
            if active_command_enabled and now-stamp > 5.0:
                commands['velocity_x'] = 0.0
                forward = 0.0
            if mode != last_mode:
                if mode == 2 and robot.state == State.IDLE and loops >= 10:
                    robot.next_state = State.RL_INIT
                elif mode == 3:
                    if robot.state == State.RL_INIT and robot.init_percentage >= 1.0:
                        controller.prev_actions[:] = 0
                        robot.next_state = State.RL_RUNNING
                        # Walking timer starts with the first forward command.
                    else:
                        print('Wait for initial pose to finish, then release and press A+RB again.')
            last_mode = mode
            if select.select([sys.stdin], [], [], 0)[0]:
                keys = os.read(sys.stdin.fileno(), 64).decode(errors='ignore').lower()
                if not keys or any(key in keys for key in ('q', 'x', '\x1b')):
                    break
            if not np.isfinite(obs).all():
                raise RuntimeError('Nonfinite observations')
            norm = np.linalg.norm(obs[:4])
            if not 0.9 <= norm <= 1.1:
                raise RuntimeError('Invalid IMU quaternion')
            obs[:4] /= norm
            active = robot.state == State.RL_RUNNING
            if args.auto_walk and active:
                if rl_start is None:
                    rl_start = now
                    print(f'AUTO: standing {args.auto_stand:g} s, then walking {args.auto_walk:g} m/s '
                          f'for {args.auto_duration:g} s, then standing.', flush=True)
                elapsed = now - rl_start
                phase = ('stand' if elapsed < args.auto_stand else
                         'walk' if elapsed < args.auto_stand + args.auto_duration else 'done')
                if phase != auto_phase:
                    print(f'AUTO: {phase} (t={elapsed:.1f} s)', flush=True)
                    auto_phase = phase
                walking = phase == 'walk' and not walking_finished
                forward = forward_command(args.auto_walk / 0.3, forward, dt) if walking else 0.0
            else:
                forward = forward_command(commands['velocity_x'], forward, dt) if active and not walking_finished else 0.0
            if active and not walking_finished and policy_start is None and forward > 0.0:
                policy_start = now
                print(f'First forward command: {walk_limit:g}-second walking interval started.', flush=True)
            obs[32:35] = [forward, 0.0, 0.0]
            if loops % 25 == 0:
                print(f"COMMAND: stick={commands['velocity_x']:+.3f} "
                      f"sent_vx={forward:+.3f} m/s "
                      f"active={active} finished={walking_finished}", flush=True)
            actions = controller.update(obs)
            if actions.shape != (12,) or not np.isfinite(actions).all():
                raise RuntimeError('Invalid policy targets')
            # Clamp every policy target to the model joint limits before it can
            # reach the actuators (the 4 Nm policy briefly exceeds them at start
            # and while walking; clamped in sim it still stands and walks).
            if robot.state == State.RL_RUNNING or robot.next_state == State.RL_RUNNING:
                outside = (actions < lower) | (actions > upper)
                if outside.any():
                    clamped_steps += 1
                    for i in np.flatnonzero(outside):
                        excess = np.degrees(max(lower[i] - actions[i], actions[i] - upper[i]))
                        worst_clamp[i] = max(worst_clamp[i], excess)
                    actions = np.clip(actions, lower, upper)
                if loops % 25 == 0 and clamped_steps:
                    worst = int(np.argmax(worst_clamp))
                    print(f'CLAMPED: {clamped_steps} steps so far; worst {cfg.joints[worst]} '
                          f'{worst_clamp[worst]:.1f} deg past its limit', flush=True)
            obs = robot.step(actions)
            send_viz(obs, robot.state)
            if active and loops % 25 == 0:
                target_deg = np.degrees(robot.joint_position_target)
                measured_deg = np.degrees(obs[7:19])
                error_deg = target_deg - measured_deg
                worst = int(np.argmax(np.abs(error_deg)))
                print(
                    f"TRACKING: {cfg.joints[worst]} "
                    f"target={target_deg[worst]:+.2f} deg "
                    f"measured={measured_deg[worst]:+.2f} deg "
                    f"error={error_deg[worst]:+.2f} deg",
                    flush=True,
                )
            loops += 1
            rate.sleep()
    except KeyboardInterrupt:
        print('Stopping.')
    except Exception as exc:
        # robot.stop() below waits forever in damping, so a traceback raised
        # after it would never appear; report the reason first.
        print(f'\nSTOPPED BY ERROR: {type(exc).__name__}: {exc}', flush=True)
        raise
    finally:
        for name in ('SIGINT', 'SIGTERM', 'SIGHUP', 'SIGTSTP'):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
        try:
            pad.stop()
            # Not robot.stop(): it waits for a Ctrl+C that is ignored above, so the
            # process never exited and kept CAN/IMU open. Same damping, then exit.
            if hasattr(robot, 'joints'):
                robot.imu.stop()
                for bus, device_id, _ in robot.joints:
                    bus.set_mode(device_id, recoil.Mode.DAMPING)
                print('Motors left in DAMPING. Exiting.', flush=True)
                robot.left_leg_transport.stop()
                robot.right_leg_transport.stop()
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, terminal_settings)


if __name__ == '__main__':
    main()
