"""Short-step launcher for the robot: stand, and take short steps forward.

    --robot legs      BHL v1.0 legs with a 5 lb weight on each shoulder (default)
    --robot robust    the same robot with 5 to 10 lb on each shoulder; the policy remembers the last 4 sensor readings
    --robot wide      like robust, but stands with the feet 18 cm apart, walks off the ankle end stops, remembers 9 readings
    --robot calm, blend, filter    like wide, trained for noisier sensors
    --robot v2        like wide with a narrower stance; trained with 5 Nm hips and knees, limited to 4 Nm here
    --robot plain, hip5    first-round policies; like robust, they walk on the ankle end stops. hip5 was trained with 5 Nm hips, 4 Nm here
    --robot biped     the lab's older biped_4Nm policy
    --robot hybrid    BHL v1.0 legs under the BHL v1.5 torso and arms; the arms must hold their pose by themselves

Goes in the Berkeley-Humanoid-Lite root on the robot computer, next to run_locomotion_gamepad.py, which it reuses
unchanged (same startup checks, gamepad buttons, joint-limit clamp and stop behaviour). It only differs in:
  - torque limits: 3.5 Nm on the four ankle motors, and the robot's own limit on hips and knees (see ROBOTS), read
    back from every motor before damping is enabled
  - forward speed is capped at 0.2 m/s
  - every control step is saved to short_step_logs/

    python run_short_step.py                     offline check; opens no CAN or serial port
    python run_short_step.py --enable-motors     powered, in a harness
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# robot: (config, hip and knee torque limit [Nm])
ROBOTS = {"legs": ("configs/policy_legs_step.yaml", 4.0), "hybrid": ("configs/policy_hybrid_step.yaml", 5.0),
          "robust": ("configs/policy_robust_memory.yaml", 4.0), "wide": ("configs/policy_robust_wide.yaml", 4.0),
          "calm": ("configs/policy_robust_calm.yaml", 4.0), "blend": ("configs/policy_robust_blend.yaml", 4.0),
          "filter": ("configs/policy_robust_filter.yaml", 4.0), "v2": ("configs/policy_robust_v2.yaml", 4.0),
          "hip5": ("configs/policy_robust_memory_hip5.yaml", 4.0), "plain": ("configs/policy_robust_plain.yaml", 4.0),
          "biped": ("configs/policy_biped_4Nm.yaml", 4.0)}
ANKLE_LIMIT, MAX_FORWARD = 3.5, 0.2
KP, KD = 20.0, 2.0


def forward_command(raw, previous, dt):
    if not math.isfinite(raw):
        raise RuntimeError("Nonfinite gamepad command")
    target = MAX_FORWARD * min(1.0, raw) if raw > 0.10 else 0.0
    if target == 0.0:
        return 0.0
    step = 0.10 * max(0.0, min(dt, 0.08))
    return previous + max(-step, min(step, target - previous))


def install(Humanoid, recoil, log_dir, hip_knee_limit):
    import numpy as np
    P = recoil.Parameter

    def enter_damping(self):
        """Humanoid.enter_damping with one limit per joint, refusing to continue unless every motor confirms it."""
        self.joint_kp = np.full(12, KP, dtype=np.float32)
        self.joint_kd = np.full(12, KD, dtype=np.float32)
        self.torque_limit = np.array([ANKLE_LIMIT if "ankle" in n else hip_knee_limit for _, _, n in self.joints], dtype=np.float32)
        for bus, i, _ in self.joints:
            bus.set_mode(i, recoil.Mode.IDLE); time.sleep(0.001)
        for k, (bus, i, name) in enumerate(self.joints):
            for register, value in ((P.POSITION_CONTROLLER_POSITION_KP, self.joint_kp[k]),
                                    (P.POSITION_CONTROLLER_VELOCITY_KP, self.joint_kd[k]),
                                    (P.POSITION_CONTROLLER_TORQUE_LIMIT, self.torque_limit[k])):
                bus._write_parameter_f32(i, register, float(value)); time.sleep(0.001)
                back = bus._read_parameter_f32(i, register, timeout=0.05)
                if back is None or not math.isclose(back, float(value), abs_tol=1e-3):
                    raise RuntimeError(f"{name} (ID {i}): wrote {value:g}, read back {back}; not enabling")
            print(f"{name}: torque limit {self.torque_limit[k]:g} Nm confirmed")
        for bus, i, _ in self.joints:
            bus.feed(i); bus.set_mode(i, recoil.Mode.DAMPING)
        print("Motors in damping")

    original_step = Humanoid.step
    state = {}

    def step(self, actions):
        obs = original_step(self, actions)
        if not state:
            log_dir.mkdir(exist_ok=True)
            path = log_dir / time.strftime("%Y%m%d_%H%M%S.csv")
            state["file"] = path.open("w", newline=""); state["csv"] = csv.writer(state["file"]); state["t0"] = time.monotonic()
            names = [n for _, _, n in self.joints]
            state["csv"].writerow(["time", "state", "qw", "qx", "qy", "qz", "gx", "gy", "gz"] + [f"pos:{n}" for n in names]
                                  + [f"vel:{n}" for n in names] + ["mode", "vx", "vy", "wz"] + [f"target:{n}" for n in names])
            print("Logging to", path)
        state["csv"].writerow([f"{time.monotonic() - state['t0']:.4f}", self.state] + [f"{v:.5f}" for v in obs]
                              + [f"{v:.5f}" for v in self.joint_position_target])
        return obs

    Humanoid.enter_damping, Humanoid.step = enter_damping, step
    return state


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--robot", choices=tuple(ROBOTS), default="legs")
    chosen, rest = parser.parse_known_args()
    if any(a.startswith(("--c", "--a")) for a in rest):
        raise SystemExit("This launcher has fixed policies and no automatic walking.")
    config, hip_knee_limit = ROBOTS[chosen.robot]
    sys.path.insert(0, str(ROOT))
    import run_locomotion_gamepad as base
    import berkeley_humanoid_lite_lowlevel.recoil as recoil
    from berkeley_humanoid_lite_lowlevel.robot.humanoid import Humanoid
    state = install(Humanoid, recoil, ROOT / "short_step_logs", hip_knee_limit)
    base.forward_command = forward_command
    sys.argv[1:] = ["--config", config, *rest]
    print(f"SHORT-STEP POLICY for {chosen.robot.upper()}: max {MAX_FORWARD} m/s; limits {hip_knee_limit} Nm hips/knees, {ANKLE_LIMIT} Nm ankles.")
    try:
        base.main()
    finally:
        if state: state["file"].close()


if __name__ == "__main__":
    main()
