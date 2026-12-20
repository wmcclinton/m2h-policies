#!/usr/bin/env python3
"""Rehearse the robot's own launcher against a simulated robot. No hardware is opened.

Runs run_short_step.py -> run_locomotion_gamepad.py -> Humanoid -> recoil exactly as installed on the robot computer, but
replaces the three cables: CAN frames go to simulated motors (by bus, motor ID, sign and calibration offset), the IMU
serial port streams IM10A frames, and the gamepad plays a script. The robot hangs in a harness until the policy starts.

    python bhl/rehearse.py --robot legs --video rehearsal.mp4

By default it uses the copy of the robot's code in robot/snapshot and the launcher and policies in robot/package.
"""
import argparse
import os
import pty
import shutil
import struct
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import ARM_POSE, ARMS  # noqa: E402

PARTS = ("hip_roll", "hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll")
# Motor wiring as documented for this robot (docs/robot-computer.md), written out independently of humanoid.py.
WIRING = {("can0", 3): ("left", 0, -1), ("can0", 1): ("left", 1, 1), ("can0", 5): ("left", 2, -1), ("can0", 7): ("left", 3, -1),
          ("can0", 11): ("left", 4, -1), ("can0", 13): ("left", 5, 1), ("can1", 4): ("right", 0, -1), ("can1", 2): ("right", 1, 1),
          ("can1", 6): ("right", 2, 1), ("can1", 8): ("right", 3, 1), ("can1", 12): ("right", 4, 1), ("can1", 14): ("right", 5, -1)}
IDLE, DAMPING, POSITION = 1, 2, 0x13


class World:
    def __init__(self, offsets, robot, load=None):
        self.m = mujoco.MjModel.from_xml_path(str(HERE/"model"/f"{'hybrid' if robot == 'hybrid' else 'legs'}.xml")); self.armed = robot == "hybrid"; self.d = mujoco.MjData(self.m)
        for side, lb in zip(("left", "right"), load or ()):           # weight on each shoulder
            b = self.m.body(f"weight_{side}").id; k = lb*.45359237/self.m.body_mass[b]; self.m.body_mass[b] *= k; self.m.body_inertia[b] *= k
        if load: mujoco.mj_setConst(self.m, self.d)
        self.m.opt.timestep = .0005; self.m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
        self.lock = threading.Lock(); self.motors = {}; self.held = True; self.frames = []; self.peak = np.zeros(12); self.alive = True
        for key, (side, k, sign) in WIRING.items():
            j = self.m.joint(f"leg_{side}_{PARTS[k]}_joint"); n = k + 6*(side == "right")
            self.motors[key] = dict(n=n, q=int(j.qposadr[0]), v=int(j.dofadr[0]), sign=sign, offset=float(offsets[n]), mode=IDLE,
                                    target=0., p={0x020: 0., 0x028: 0., 0x030: 0.})
        rng = np.random.default_rng(1); legs = [o["q"] for o in self.motors.values()]; self.d.qpos[legs] = rng.uniform(-.1, .1, 12)
        for side in ("left", "right"): self.d.joint(f"leg_{side}_knee_pitch_joint").qpos = .25
        if self.armed:
            arms = [self.m.joint(n).id for n in ARMS]; self.arm_q, self.arm_v = self.m.jnt_qposadr[arms], self.m.jnt_dofadr[arms]
            self.d.qpos[self.arm_q] = ARM_POSE
        self.d.qpos[2] = .012; mujoco.mj_forward(self.m, self.d); self.t0 = time.monotonic()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while self.alive:
            goal = time.monotonic() - self.t0
            with self.lock:
                for _ in range(80):
                    if self.d.time >= goal: break
                    self.physics()
            time.sleep(.001)

    def physics(self):
        d = self.d; tau = np.zeros(12)
        for o in self.motors.values():
            kp, kd, lim = o["p"][0x020], o["p"][0x028], o["p"][0x030]
            if o["mode"] == POSITION: t = kp*(o["target"]*o["sign"] - o["offset"] - d.qpos[o["q"]]) - kd*d.qvel[o["v"]]
            elif o["mode"] == DAMPING: t = -kd*d.qvel[o["v"]]
            else: t = 0.
            tau[o["n"]] = np.clip(t, -lim, lim)
        d.ctrl[:12] = tau; self.peak = np.maximum(self.peak, np.abs(tau))
        if self.armed: d.ctrl[12:] = np.clip(20*(ARM_POSE - d.qpos[self.arm_q]) - d.qvel[self.arm_v], -10, 10)   # arm controller
        d.qfrc_applied[:6] = 0
        if self.held:                                   # harness: a stiff spring on the trunk
            d.qfrc_applied[:3] = 4000*(np.array([0, 0, .012]) - d.qpos[:3]) - 300*d.qvel[:3]
            d.qfrc_applied[3:6] = -300*2*d.qpos[4:7]*np.sign(d.qpos[3]) - 20*d.qvel[3:6]
        mujoco.mj_step(self.m, d)
        if len(self.frames) <= d.time*25: self.frames.append((d.time, d.qpos.copy(), self.held))


WORLD = None


class FakeCan:
    def __init__(self, interface=None, channel=None, bitrate=None, **_):
        assert bitrate == 1_000_000; self.channel, self.rx = channel, deque()

    def send(self, msg, timeout=None):
        f, i = msg.arbitration_id >> 7, msg.arbitration_id & 0x7F; data = bytes(msg.data)
        o = WORLD.motors.get((self.channel, i))
        if o is None: return                             # nobody answers on a wrong ID
        with WORLD.lock:
            raw = lambda: (WORLD.d.qpos[o["q"]] + o["offset"])*o["sign"]; vel = lambda: WORLD.d.qvel[o["v"]]*o["sign"]
            if f == 0 and data[1] == i: o["mode"] = data[0]
            elif f == 6:
                o["target"] = struct.unpack("<ff", data)[0]; self.reply(5, i, struct.pack("<ff", raw(), vel()))
            elif f == 12:
                reg = struct.unpack("<H", data[1:3])[0]
                if data[0] == 0x40: self.reply(11, i, struct.pack("<f", {0x060: raw(), 0x054: vel()}.get(reg, o["p"].get(reg, 0.))))
                elif data[0] == 0x20: o["p"][reg] = struct.unpack("<f", data[4:8])[0]

    def reply(self, f, i, data):
        import can
        self.rx.append(can.Message(arbitration_id=(f << 7) | i, is_extended_id=False, data=data))

    def recv(self, timeout=None):
        end = time.monotonic() + (timeout or 0)
        while not self.rx:
            if time.monotonic() >= end: return None
            time.sleep(.0002)
        return self.rx.popleft()

    def shutdown(self): pass


class FakeSerial:
    is_open = True

    def __init__(self, port, baud, timeout=None): assert baud == 115200, baud; self.buf = b""; self.next = time.monotonic()

    def read(self, n):
        while len(self.buf) < n:
            time.sleep(max(0, self.next - time.monotonic())); self.next = max(self.next + .01, time.monotonic() - .02)
            with WORLD.lock: q, w = WORLD.d.sensor("quat").data.copy(), np.degrees(WORLD.d.sensor("gyro").data)
            for kind, v in ((0x52, np.r_[w, 0]/2000), (0x59, q)):
                f = struct.pack("<BBhhhh", 0x55, kind, *[int(np.clip(x*32768, -32768, 32767)) for x in v]); self.buf += f + bytes([sum(f) & 255])
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def cancel_read(self): pass
    def close(self): pass


def gamepad_script(stand, walk):
    """(seconds after the launcher has accepted the startup button check, [(event, value), ...])"""
    go = 8.5; moving = go + stand
    return [(2.5, [("BTN_SOUTH", 1), ("BTN_TL", 1)]), (2.8, [("BTN_SOUTH", 0), ("BTN_TL", 0)]),
            (go, [("BTN_SOUTH", 1), ("BTN_TR", 1)]), (go + .3, [("BTN_SOUTH", 0), ("BTN_TR", 0)])] + \
           [(moving + k, [("ABS_Y", -32768 + k % 2)]) for k in range(int(walk))] + \
           [(moving + walk, [("ABS_Y", 0)]), (moving + walk + 4, [("BTN_NORTH", 1)])]


def main():
    global WORLD
    p = argparse.ArgumentParser(); p.add_argument("--repo", type=Path, default=HERE.parent/"robot/snapshot"); p.add_argument("--robot", choices=("legs", "hybrid", "robust", "wide", "calm", "blend"), default="legs"); p.add_argument("--video")
    p.add_argument("--stand", type=float, default=5); p.add_argument("--walk", type=float, default=15)
    p.add_argument("--load", type=float, nargs=2, metavar=("LEFT", "RIGHT"), help="weight on each shoulder [lb]; default: the model's 5 lb")
    p.add_argument("--encoder-error", type=float, default=0, help="calibration error of every joint, up to this many degrees")
    a = p.parse_args(); repo = a.repo.resolve(); video = a.video and str(Path(a.video).resolve())
    work = Path(tempfile.mkdtemp(prefix="rehearsal_"))         # the robot's code, with the package installed on top
    shutil.copytree(repo, work, symlinks=False, dirs_exist_ok=True); shutil.copytree(HERE.parent/"robot/package", work, dirs_exist_ok=True)
    repo = work; os.chdir(repo)
    sys.path[:0] = [str(repo), str(repo/"source/berkeley_humanoid_lite_lowlevel")]
    import can
    import inputs
    import serial
    import yaml
    cal = yaml.safe_load((repo/"source/berkeley_humanoid_lite_lowlevel/scripts/motor/standing_preflight/standing_setup/calibration_standing.yaml").read_text())
    can.interface.Bus = FakeCan; serial.Serial = FakeSerial
    error = np.radians(np.random.default_rng(2).uniform(-a.encoder_error, a.encoder_error, 12))     # the launcher does not know about it
    WORLD = World(np.array(cal["position_offsets"], float) + error, a.robot, a.load); script = deque(gamepad_script(a.stand, a.walk)); clock = {"stop": 0}

    def get_gamepad():
        if "t" not in clock:                             # tap the stop button until the launcher has seen it
            time.sleep(.5)
            if clock["stop"] or not any(o["p"][0x030] for o in WORLD.motors.values()):
                clock["stop"] ^= 1
                return [type("E", (), dict(code="BTN_NORTH", state=clock["stop"]))()]
            clock["t"] = time.monotonic()
        if not script: time.sleep(3600)
        t, events = script.popleft(); time.sleep(max(0, clock["t"] + t - time.monotonic()))
        return [type("E", (), dict(code=c, state=v))() for c, v in events]
    inputs.get_gamepad = get_gamepad
    master, slave = pty.openpty(); os.dup2(slave, 0); sys.stdin = os.fdopen(0)          # the launcher insists on a terminal
    import run_short_step
    from berkeley_humanoid_lite_lowlevel.robot.humanoid import Humanoid
    step = Humanoid.step; began = {}

    def watched(self, actions):
        obs = step(self, actions)
        if self.state == 3 and not began: began["t"] = WORLD.d.time; print("REHEARSAL: policy running; harness released in 1 s")
        if began and WORLD.held and WORLD.d.time > began["t"] + 1:
            with WORLD.lock: WORLD.held = False
        return obs
    Humanoid.step = watched
    sys.argv = ["run_short_step.py", "--robot", a.robot, "--enable-motors"]; error = None
    try: run_short_step.main()
    except BaseException as e: error = f"{type(e).__name__}: {e}"
    WORLD.alive = False; time.sleep(.1)
    free = [(t, q) for t, q, held in WORLD.frames if not held]
    tilt = [np.degrees(np.arccos(np.clip(1 - 2*(q[4]**2 + q[5]**2), -1, 1))) for _, q in free] or [999]
    print("\n===== REHEARSAL RESULT =====\nlauncher error:", error, f"\nseconds without harness: {free[-1][0] - free[0][0] if free else 0:.1f}")
    print(f"max tilt {max(tilt):.1f} deg; travelled {free[-1][1][0] - free[0][1][0] if free else 0:+.2f} m forward, {free[-1][1][1] - free[0][1][1] if free else 0:+.2f} m sideways")
    print("peak motor torque [Nm]:", dict(zip([f"{s}_{k}" for s in ("L", "R") for k in PARTS], WORLD.peak.round(2).tolist())))
    print("final motor modes:", {DAMPING: "damping", IDLE: "idle", POSITION: "POSITION"}.get(next(iter({o['mode'] for o in WORLD.motors.values()})), "?"), len({o["mode"] for o in WORLD.motors.values()}) == 1)
    if video:
        import imageio.v2 as imageio
        m, d = WORLD.m, mujoco.MjData(WORLD.m); r = mujoco.Renderer(m, 720, 960); c = mujoco.MjvCamera(); out = []
        c.type = mujoco.mjtCamera.mjCAMERA_TRACKING; c.trackbodyid = m.body("base").id; c.distance, c.azimuth, c.elevation = 2., 130, -12
        for _, q, _ in WORLD.frames: d.qpos[:] = q; mujoco.mj_forward(m, d); d.light_xpos[0, :2] = d.qpos[:2] + (1, -1); r.update_scene(d, c); out.append(r.render().copy())
        imageio.mimwrite(video, out, fps=25, quality=8, macro_block_size=None); print("video", video)
    sys.stdout.flush(); os._exit(0 if error is None and max(tilt) < 30 else 1)


if __name__ == "__main__":
    main()
