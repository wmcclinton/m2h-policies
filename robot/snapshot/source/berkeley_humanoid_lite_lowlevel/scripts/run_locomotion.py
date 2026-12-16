# Copyright (c) 2025, The Berkeley Humanoid Lite Project Developers.

import os

from loop_rate_limiters import RateLimiter

from berkeley_humanoid_lite_lowlevel.robot import Humanoid
from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController
from berkeley_humanoid_lite_lowlevel.policy.config import Cfg


# Load configuration
cfg = Cfg.from_arguments()

print(f"Policy frequency: {1 / cfg.policy_dt} Hz")

# CHANGED: the UDP stream only feeds Berkeley's visualizer at 172.28.0.5. It is off unless
# BHL_VISUALIZER_UDP=1, so a busy port 11000 can't stop the controller from starting.
udp = None
if os.environ.get("BHL_VISUALIZER_UDP") == "1":
    from cc.udp import UDP
    udp = UDP(("0.0.0.0", 11000), ("172.28.0.5", 11000))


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
