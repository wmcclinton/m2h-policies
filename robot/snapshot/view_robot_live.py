"""Live MuJoCo mirror of the real robot. Display only: sends nothing to the robot.

Receives the 35-float state packet streamed by run_locomotion_gamepad.py --viz-host
  [0:4] IMU quaternion (w, x, y, z)   [4:7] angular velocity (rad/s)
  [7:19] joint positions (rad)        [19:31] joint velocities (rad/s)
  [31] robot state (1 idle, 2 init, 3 policy)   [32:35] command (vx, vy, wz)
and poses the biped model kinematically (no physics stepping, so nothing drifts).
The base is shown at a fixed spot with the lowest point of the model on the floor;
position is not estimated on the real robot, only orientation and joints.

Usage (on the PC that has a display):
  .venv/bin/python view_robot_live.py              # listen on 0.0.0.0:11000
"""
import argparse
import socket
import sys
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

JOINTS = [f"leg_{side}_{name}_joint" for side in ("left", "right")
          for name in ("hip_roll", "hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll")]
STATES = {0: "INVALID", 1: "IDLE (damping)", 2: "RL_INIT (moving to pose)", 3: "RL_RUNNING (policy)",
          4: "MONITOR (no torque)"}
PACKET = 35


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=11000)
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--model", default="source/berkeley_humanoid_lite_assets/data/robots/berkeley_humanoid/berkeley_humanoid_lite/mjcf/bhl_biped_scene.xml")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent / "guarded_standing"))
    from guard_model import load_model  # resolves mesh paths
    model = load_model(Path(args.model).resolve())
    data = mujoco.MjData(model)

    # Map packet joint order to model qpos addresses by name, never by position.
    qadr = []
    for name in JOINTS:
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j < 0:
            raise ValueError(f"Model has no joint {name}")
        qadr.append(model.jnt_qposadr[j])
    qadr = np.array(qadr)
    robot_geoms = np.flatnonzero(model.geom_bodyid != 0)  # skip the floor

    latest = {"packet": None, "stamp": None, "count": 0, "bad": 0}
    lock = threading.Lock()

    def receive():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((args.bind, args.port))
        print(f"Listening for robot state on {args.bind}:{args.port}")
        while True:
            buffer, _ = sock.recvfrom(4096)
            packet = np.frombuffer(buffer, dtype=np.float32)
            with lock:
                if packet.shape != (PACKET,) or not np.isfinite(packet).all():
                    latest["bad"] += 1
                    continue
                latest["packet"], latest["stamp"] = packet.copy(), time.monotonic()
                latest["count"] += 1

    threading.Thread(target=receive, daemon=True).start()

    def place_on_floor():
        # Lowest corner of every robot geom's bounding box, in world z.
        data.qpos[2] = 0.0
        mujoco.mj_kinematics(model, data)
        center, half = model.geom_aabb[robot_geoms, :3], model.geom_aabb[robot_geoms, 3:]
        zrow = data.geom_xmat[robot_geoms].reshape(-1, 3, 3)[:, 2, :]
        bottom = data.geom_xpos[robot_geoms, 2] + np.sum(zrow * center, 1) - np.sum(np.abs(zrow) * half, 1)
        data.qpos[2] = -bottom.min()
        mujoco.mj_kinematics(model, data)

    data.qpos[3:7] = [1, 0, 0, 0]
    place_on_floor()
    rate_window = (time.monotonic(), 0)
    rate = 0.0

    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.lookat[:] = [0, 0, 0.45]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.8, 135, -15
        while viewer.is_running():
            with lock:
                packet, stamp, count, bad = latest["packet"], latest["stamp"], latest["count"], latest["bad"]
            now = time.monotonic()
            if now - rate_window[0] >= 1.0:
                rate = (count - rate_window[1]) / (now - rate_window[0])
                rate_window = (now, count)

            if packet is None:
                status = f"Waiting for robot packets on UDP {args.port} ..."
                detail = "Start monitor_robot.py, or the launcher with --viz-host"
            else:
                quat = packet[0:4] / max(np.linalg.norm(packet[0:4]), 1e-6)
                data.qpos[3:7] = quat
                data.qpos[qadr] = packet[7:19]
                place_on_floor()
                age = now - stamp
                w, x, y, z = quat
                roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
                pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
                stale = "   ** STALE: NO DATA **" if age > 0.5 else ""
                status = f"{STATES.get(int(round(packet[31])), packet[31])}{stale}"
                detail = (f"age {age * 1000:.0f} ms  rate {rate:.0f} Hz  bad {bad}\n"
                          f"roll {roll:+.1f} deg  pitch {pitch:+.1f} deg\n"
                          f"cmd vx {packet[32]:+.2f}  vy {packet[33]:+.2f}  wz {packet[34]:+.2f}")
                worst = int(np.argmax(np.abs(packet[19:31])))
                detail += f"\nfastest joint {JOINTS[worst][4:-6]} {packet[19 + worst]:+.2f} rad/s"
            viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, status, detail))
            viewer.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    main()
