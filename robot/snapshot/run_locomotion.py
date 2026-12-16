# Copyright (c) 2025, The Berkeley Humanoid Lite Project Developers.

try:
    from cc.udp import UDP  # optional: only streams observations to the visualizer
except ImportError:  # CHANGED: upstream required it
    UDP = None
from loop_rate_limiters import RateLimiter

from berkeley_humanoid_lite_lowlevel.robot import Humanoid
from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController
from berkeley_humanoid_lite_lowlevel.policy.config import Cfg


# Load configuration
cfg = Cfg.from_arguments()

print(f"Policy frequency: {1 / cfg.policy_dt} Hz")

udp = UDP(("0.0.0.0", 11000), ("172.28.0.5", 11000)) if UDP else None


# Initialize and start policy controller
controller = RlController(cfg)
controller.load_policy()

rate = RateLimiter(1 / cfg.policy_dt)

robot = Humanoid()

robot.enter_damping()

obs = robot.reset()

try:
    while True:
        actions = controller.update(obs)
        obs = robot.step(actions)
        if udp:
            udp.send_numpy(obs)

        rate.sleep()

except KeyboardInterrupt:
    robot.stop()

print("Stopped.")
