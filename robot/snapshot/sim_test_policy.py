"""Test a policy in MuJoCo before it touches hardware. No CAN, serial or motors.

Runs the same RlController + config the real launcher uses, on the biped model,
with the gains the real robot actually applies (Humanoid.enter_damping hard-codes
kp=20, kd=2, torque limit 4 N*m; the yaml joint_kp/kd/effort_limits are ignored
on hardware). Use --gains config to instead use the yaml values (training gains).

Examples:
  .venv/bin/python sim_test_policy.py --config configs/policy_biped_50hz.yaml
  .venv/bin/python sim_test_policy.py --config configs/<new>.yaml --vx 0.2 --seconds 30
  .venv/bin/python sim_test_policy.py --config configs/<new>.yaml --push 15 --headless
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from omegaconf import OmegaConf

HARDWARE_KP, HARDWARE_KD, HARDWARE_TORQUE = 20.0, 2.0, 4.0
FALL_DROP, FALL_TILT_DEG = 0.20, 50.0  # base origin is near the feet in this model; use drop


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default='configs/policy_biped_50hz.yaml')
    parser.add_argument('--model', default='source/berkeley_humanoid_lite_assets/data/robots/berkeley_humanoid/berkeley_humanoid_lite/mjcf/bhl_biped_scene.xml')
    parser.add_argument('--gains', choices=('hardware', 'config'), default='hardware')
    parser.add_argument('--torque-limit', type=float, default=HARDWARE_TORQUE, help='hardware mode only')
    parser.add_argument('--vx', type=float, default=0.0)
    parser.add_argument('--vy', type=float, default=0.0)
    parser.add_argument('--wz', type=float, default=0.0)
    parser.add_argument('--stand-seconds', type=float, default=2.0, help='zero command before the velocity command starts')
    parser.add_argument('--seconds', type=float, default=20.0)
    parser.add_argument('--clip-limits', action='store_true', help='clamp targets to the joint limits instead of only reporting them')
    parser.add_argument('--latency-ms', type=float, default=0.0, help='delay before a new target reaches the motors')
    parser.add_argument('--push', type=float, default=0.0, help='sideways push force [N] for 0.2 s every 5 s')
    parser.add_argument('--headless', action='store_true', help='no viewer, run as fast as possible')
    args = parser.parse_args()

    from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'guarded_standing'))
    from guard_model import load_model

    cfg = OmegaConf.load(args.config)
    cfg.command_velocity = [0.0, 0.0, 0.0]
    if cfg.num_actions != 12 or cfg.num_joints != 12:
        raise ValueError('This test requires the 12-joint biped policy')
    controller = RlController(cfg)
    controller.load_policy()

    model = load_model(Path(args.model).resolve())
    model.opt.timestep = cfg.physics_dt
    data = mujoco.MjData(model)
    substeps = int(round(cfg.policy_dt / cfg.physics_dt))

    joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in cfg.joints]
    actuators = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in cfg.joints]
    if min(joints) < 0 or min(actuators) < 0:
        raise ValueError('Config joint names do not match the model')
    qadr, dadr = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    lower, upper = model.jnt_range[joints, 0], model.jnt_range[joints, 1]
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'base')

    if args.gains == 'hardware':
        kp = np.full(12, HARDWARE_KP)
        kd = np.full(12, HARDWARE_KD)
        limit = np.full(12, args.torque_limit)
    else:
        kp, kd, limit = (np.asarray(cfg[k], dtype=np.float64) for k in ('joint_kp', 'joint_kd', 'effort_limits'))
    print(f'Gains ({args.gains}): kp {kp[0]:g}, kd {kd[0]:g}, torque limit {limit[0]:g} N*m; '
          f'yaml has kp {cfg.joint_kp[0]:g}, kd {cfg.joint_kd[0]:g}, limit {cfg.effort_limits[0]:g}')

    # Start in the policy's default pose with the feet just touching the floor.
    data.qpos[3:7] = [1, 0, 0, 0]
    data.qpos[qadr] = cfg.default_joint_positions
    geoms = np.flatnonzero(model.geom_bodyid != 0)
    mujoco.mj_kinematics(model, data)
    zrow = data.geom_xmat[geoms].reshape(-1, 3, 3)[:, 2, :]
    bottom = (data.geom_xpos[geoms, 2] + np.sum(zrow * model.geom_aabb[geoms, :3], 1)
              - np.sum(np.abs(zrow) * model.geom_aabb[geoms, 3:], 1))
    data.qpos[2] = -bottom.min() + 0.002
    mujoco.mj_forward(model, data)
    start_xy = data.qpos[0:2].copy()
    start_height = data.xpos[base, 2]

    obs = np.zeros(35, dtype=np.float32)
    target = np.asarray(cfg.default_joint_positions, dtype=np.float64)
    delay = int(round(args.latency_ms / 1000 / cfg.physics_dt))
    pending = [target.copy()] * (delay + 1)  # targets in flight, oldest first, one per physics step
    steps = int(args.seconds / cfg.policy_dt)
    stats = {'saturated': 0, 'torque_samples': 0, 'max_torque': 0.0, 'limit_violations': 0,
             'max_tilt': 0.0, 'fell_at': None, 'vx': [], 'limit_joints': {}, 'limit_times': []}

    viewer = None
    if not args.headless:
        viewer =mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)

    for step in range(steps):
        t = step * cfg.policy_dt
        wall = time.perf_counter()
        command = [args.vx, args.vy, args.wz] if t >= args.stand_seconds else [0.0, 0.0, 0.0]

        obs[0:4] = data.qpos[3:7]
        obs[4:7] = data.qvel[3:6]  # free-joint angular velocity is in the body frame, like the IMU
        obs[7:19] = data.qpos[qadr]
        obs[19:31] = data.qvel[dadr]
        obs[31] = 3
        obs[32:35] = command
        actions = controller.update(obs)
        if not np.isfinite(actions).all():
            raise RuntimeError(f'Policy produced nonfinite actions at t={t:.2f}s')
        outside = np.flatnonzero((actions < lower) | (actions > upper))
        stats['limit_violations'] += int(len(outside) > 0)
        if len(outside):
            stats['limit_times'].append(round(t, 2))
        for i in outside.tolist():
            over = float(np.degrees(max(lower[i] - actions[i], actions[i] - upper[i])))
            stats['limit_joints'][cfg.joints[i]] = max(stats['limit_joints'].get(cfg.joints[i], 0.0), over)
        new_target = np.asarray(actions, dtype=np.float64)
        if args.clip_limits:
            new_target = np.clip(new_target, lower, upper)

        data.xfrc_applied[base, :] = 0
        if args.push and t > args.stand_seconds and (t % 5.0) < 0.2:
            data.xfrc_applied[base, 1] = args.push

        for _ in range(substeps):
            pending.append(new_target)
            target = pending.pop(0)
            torque = kp * (target - data.qpos[qadr]) - kd * data.qvel[dadr]
            stats['saturated'] += int(np.sum(np.abs(torque) > limit))
            stats['torque_samples'] += 12
            torque = np.clip(torque, -limit, limit)
            stats['max_torque'] = max(stats['max_torque'], float(np.abs(torque).max()))
            data.ctrl[actuators] = torque
            mujoco.mj_step(model, data)

        w, x, y, z = data.qpos[3:7]
        height = data.xpos[base, 2] - start_height  # change since start
        tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
        stats['max_tilt'] = max(stats['max_tilt'], tilt)
        if t >= args.stand_seconds:
            stats['vx'].append(data.qvel[0])
        if stats['fell_at'] is None and (-height > FALL_DROP or tilt > FALL_TILT_DEG):
            stats['fell_at'] = t
            print(f'FELL at t={t:.2f}s (height {height:.2f} m, tilt {tilt:.0f} deg)')

        if step % int(1 / cfg.policy_dt) == 0:
            print(f't={t:5.1f}s  height {height:.3f} m  tilt {tilt:5.1f} deg  '
                  f'vx {data.qvel[0]:+.2f} m/s  cmd {command[0]:+.2f}', flush=True)
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              f'SIM t={t:.1f}s  {args.gains} gains',
                              f'cmd vx {command[0]:+.2f}  vy {command[1]:+.2f}  wz {command[2]:+.2f}\n'
                              f'height {height:.2f} m  tilt {tilt:.1f} deg'
                              + ('\nFELL' if stats['fell_at'] is not None else '')))
            viewer.sync()
            time.sleep(max(0.0, cfg.policy_dt - (time.perf_counter() - wall)))

    distance = np.linalg.norm(data.qpos[0:2] - start_xy)
    saturation = 100 * stats['saturated'] / max(stats['torque_samples'], 1)
    mean_vx = float(np.mean(stats['vx'])) if stats['vx'] else 0.0
    print('\n===== SIM RESULT =====')
    print(f'policy        {cfg.policy_checkpoint_path}')
    fell = 'no' if stats['fell_at'] is None else f"YES at {stats['fell_at']:.2f}s"
    print(f'fell          {fell}')
    print(f'max tilt      {stats["max_tilt"]:.1f} deg')
    print(f'mean vx       {mean_vx:+.3f} m/s (commanded {args.vx:+.3f})')
    print(f'distance      {distance:.2f} m')
    print(f'max torque    {stats["max_torque"]:.2f} N*m, saturated {saturation:.1f}% of samples')
    print(f'targets outside joint limits: {stats["limit_violations"]} policy steps '
          '(the real launcher stops on the first one)')
    if stats['limit_times']:
        print(f"  at t = {stats['limit_times'][:10]}{' ...' if len(stats['limit_times']) > 10 else ''} s")
    for name, over in stats['limit_joints'].items():
        print(f'  {name}: up to {over:.2f} deg past its limit')
    ok = stats['fell_at'] is None and stats['limit_violations'] == 0
    print('PASS' if ok else 'FAIL')
    if viewer is not None:
        viewer.close()
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
