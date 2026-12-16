"""Watch the real robot in MuJoCo without running a policy or applying torque.

Reads joint angles over CAN (parameter reads only) and the IMU over serial, and
streams them to view_robot_live.py. It never sets a motor mode, never sends a
target and never writes a parameter, so motors stay in whatever mode they are in
(normally IDLE = limp). Joint ids, directions and calibration come from Humanoid.

Usage:
  .venv/bin/python view_robot_live.py        # terminal 1
  .venv/bin/python monitor_robot.py          # terminal 2 (needs can0/can1 up)
"""
import argparse
import socket
import time

import numpy as np

import berkeley_humanoid_lite_lowlevel.recoil as recoil
import berkeley_humanoid_lite_lowlevel.robot.humanoid as humanoid_module

MONITOR_STATE = 4  # shown by view_robot_live.py as "MONITOR (no torque)"


class NoGamepad:
    """Humanoid starts a gamepad reader; the monitor does not need one."""
    commands = {"mode_switch": 0, "velocity_x": 0.0, "velocity_y": 0.0, "velocity_yaw": 0.0}

    def run(self):
        pass

    def stop(self):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--viz-host', default='127.0.0.1')
    parser.add_argument('--viz-port', type=int, default=11000)
    parser.add_argument('--timeout', type=float, default=0.01, help='per-joint CAN read timeout [s]')
    args = parser.parse_args()

    # Construct Humanoid for its bus/IMU setup and joint tables only. Its __init__
    # opens CAN and the IMU but sends nothing to the motors; enter_damping(),
    # step() and stop() are the calls that change motor modes, and none are used here.
    humanoid_module.Se2Gamepad = NoGamepad
    robot = humanoid_module.Humanoid()
    directions = robot.joint_axis_directions.astype(np.float64)
    offsets = robot.position_offsets.astype(np.float64)
    names = [name for _, _, name in robot.joints]

    viz = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    viz.setblocking(False)
    print(f'Streaming to {args.viz_host}:{args.viz_port}. Motors are NOT enabled. Ctrl+C to quit.')

    position = np.zeros(12)
    previous = None
    missing = np.zeros(12, dtype=int)
    packet = np.zeros(35, dtype=np.float32)
    last_print, loops, last_time = time.monotonic(), 0, time.monotonic()
    try:
        while True:
            for i, (bus, device_id, _) in enumerate(robot.joints):
                raw = bus._read_parameter_f32(device_id, recoil.Parameter.POSITION_CONTROLLER_POSITION_MEASURED,
                                              timeout=args.timeout)
                if raw is None:
                    missing[i] += 1
                else:
                    position[i] = raw * directions[i] - offsets[i]
            now = time.monotonic()
            # Velocity from position differences; halves the CAN traffic.
            velocity = np.zeros(12) if previous is None else (position - previous) / max(now - last_time, 1e-3)
            previous, last_time = position.copy(), now

            packet[0:4] = robot.imu.quaternion
            packet[4:7] = np.deg2rad(robot.imu.angular_velocity)
            packet[7:19] = position
            packet[19:31] = velocity
            packet[31] = MONITOR_STATE
            packet[32:35] = 0.0
            try:
                viz.sendto(packet.tobytes(), (args.viz_host, args.viz_port))
            except OSError:
                pass
            loops += 1

            if now - last_print >= 2.0:
                rate = loops / (now - last_print)
                quat_norm = np.linalg.norm(packet[0:4])
                print(f'{rate:5.1f} Hz  IMU |q|={quat_norm:.2f}' + ('' if 0.9 < quat_norm < 1.1 else ' (no IMU data!)'))
                print('  ' + '  '.join(f'{n.replace("_joint", "")} {np.degrees(p):+6.1f}' for n, p in zip(names, position)))
                if missing.any():
                    print('  NO REPLY: ' + ', '.join(f'{names[i]} x{missing[i]}' for i in np.flatnonzero(missing)))
                missing[:] = 0
                last_print, loops = now, 0
    except KeyboardInterrupt:
        pass
    finally:
        robot.imu.stop()
        robot.left_leg_transport.stop()
        robot.right_leg_transport.stop()
        print('Monitor stopped. No motor modes were changed.')


if __name__ == '__main__':
    main()
