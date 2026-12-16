#!/usr/bin/env python3
"""Record the repository's actual MuJoCo policy loop. No hardware controller.
Use with the existing working play_mujoco.py and its corrected model paths.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import time

import numpy as np


class RecordingComplete(Exception):
    pass


def print_sample(step, elapsed, names, measured, target):
    print(f'\nSIMULATION step={step} policy_time={elapsed:.2f}s; angles in degrees', flush=True)
    print('Joint                              measured     target target-minus-measured')
    for name, q, t in zip(names, measured, target):
        print(f'{name:34s} {math.degrees(q):+9.2f} {math.degrees(t):+10.2f} {math.degrees(t-q):+12.2f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--config', type=Path, default=Path('configs/policy_biped_50hz.yaml'))
    parser.add_argument('--seconds', type=float, default=20)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('--seconds must be positive and finite')
    repo = args.repo.expanduser().resolve()
    config = args.config.expanduser()
    if not config.is_absolute(): config = repo/config
    output = (args.output_dir.expanduser().resolve() if args.output_dir else
              repo/'sim_standing_logs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    sys.path.insert(0, str(repo/'source/berkeley_humanoid_lite'))
    sys.path.insert(0, str(repo/'source/berkeley_humanoid_lite_lowlevel'))
    os.chdir(repo)
    from omegaconf import OmegaConf
    from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController
    import importlib
    sim = importlib.import_module("berkeley_humanoid_lite.environments.mujoco")
    cfg = OmegaConf.load(config)
    if cfg.num_joints != 12 or cfg.num_actions != 12 or cfg.num_observations != 45 or cfg.history_length != 0:
        raise ValueError('This logger requires the 12-joint, 45-observation biped policy')
    dt = float(cfg.policy_dt)
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('Invalid policy_dt')
    names = list(cfg.joints)
    checkpoint = Path(cfg.policy_checkpoint_path)
    if not checkpoint.is_absolute(): checkpoint = repo/checkpoint
    metadata = dict(mode='simulation_only', config=OmegaConf.to_container(cfg,resolve=True),
        checkpoint=str(checkpoint.resolve()), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        note='Rows are pre-step sensor readings and corresponding policy targets; previous actions follow the original controller. No physical hardware is opened.')
    output.mkdir(parents=True,exist_ok=False)
    fields = ['step','policy_time_s','wall_time_s']
    fields += ['base_qw','base_qx','base_qy','base_qz','gyro_x_rad_s','gyro_y_rad_s','gyro_z_rad_s']
    for group in ('measured_rad','velocity_rad_s','previous_action','raw_action','target_rad'):
        fields += [f'{group}:{n}' for n in names]
    fields += [f'policy_obs:{i}' for i in range(45)]
    steps = max(1, math.ceil(args.seconds/dt))
    state = dict(step=0, samples={}, robot=None, start=None)
    original_init = sim.MujocoSimulator.__init__
    original_update = RlController.update
    original_gamepad = sim.Se2Gamepad
    saved_argv = sys.argv[:]

    def construct(robot, *a, **kw):
        # Track even a partially initialized simulator for viewer cleanup.
        state['robot'] = robot
        original_init(robot,*a,**kw)
        model=robot.mj_model
        import mujoco
        metadata['sensors']=[dict(name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_SENSOR,i),
            address=int(model.sensor_adr[i]), dimension=int(model.sensor_dim[i]),
            type=int(model.sensor_type[i]),object_id=int(model.sensor_objid[i])) for i in range(model.nsensor)]
        metadata['actuator_joints']=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,int(model.actuator_trnid[i,0])) for i in range(model.nu)]

    try:
        with (output/'trace.csv').open('x',newline='') as stream:
            writer=csv.writer(stream); writer.writerow(fields)

            def record(controller, observations):
                step=state['step']
                if step >= steps: raise RecordingComplete
                if state['start'] is None: state['start']=time.monotonic()
                robot=state['robot']
                if robot is not None and not robot.mj_viewer.is_running():
                    raise RecordingComplete
                obs=np.asarray(observations).copy()
                previous=controller.prev_actions.copy()
                targets=np.asarray(original_update(controller,observations)).copy()
                policy_obs=controller.policy_observations.copy().reshape(-1)
                raw=controller.policy_actions.copy().reshape(-1)
                if obs.shape != (35,) or targets.shape != (12,) or policy_obs.shape != (45,):
                    raise ValueError('Unexpected observation or action shape')
                if not np.allclose(obs[32:35],0) or not np.allclose(policy_obs[:3],0):
                    raise ValueError('Nonzero walking commands detected')
                writer.writerow([step,step*dt,time.monotonic()-state['start']]+obs[:7].tolist()+
                    obs[7:19].tolist()+obs[19:31].tolist()+previous.tolist()+raw.tolist()+targets.tolist()+policy_obs.tolist())
                if step % 50 == 0: stream.flush()
                sample=dict(step=step,policy_time_s=step*dt,robot_observation=obs.tolist(),
                    policy_observation=policy_obs.tolist(),previous_action=previous.tolist(),
                    raw_action=raw.tolist(),target_rad=targets.tolist(),
                    measured_deg=np.degrees(obs[7:19]).tolist(),target_deg=np.degrees(targets).tolist())
                for label, when in [('startup',0),('after_1s',1),('after_5s',5),('after_10s',10)]:
                    if label not in state['samples'] and step*dt>=when:
                        state['samples'][label]=sample
                        print_sample(step,step*dt,names,obs[7:19],targets)
                        print('  policy gravity:',policy_obs[6:9], 'gyro rad/s:',policy_obs[3:6],flush=True)
                state['samples']['last']=sample
                state['step']+=1
                return targets

            sim.Se2Gamepad=lambda:SimpleNamespace(commands=dict(mode_switch=0,velocity_x=0.,velocity_y=0.,velocity_yaw=0.),run=lambda:None,stop=lambda:None)
            sim.MujocoSimulator.__init__=construct
            RlController.update=record
            sys.argv=[str(repo/'scripts/sim2sim/play_mujoco.py'),'--config',str(config)]
            print('SIMULATION ONLY; zero walking commands; recording to',output,flush=True)
            try:
                runpy.run_path(sys.argv[0],run_name='__main__')
            except RecordingComplete:
                print('Recording finished or viewer closed.')
            except KeyboardInterrupt:
                print('Recording interrupted; saving partial results.')
    finally:
        sim.Se2Gamepad=original_gamepad
        sim.MujocoSimulator.__init__=original_init
        RlController.update=original_update
        sys.argv=saved_argv
        robot=state['robot']
        if robot is not None and hasattr(robot,'mj_viewer'):
            robot.mj_viewer.close()
        metadata['recorded_steps']=state['step']
        metadata['samples']=state['samples']
        with (output/'summary.json').open('x') as f:
            json.dump(metadata,f,indent=2)
        if 'last' in state['samples']:
            last=state['samples']['last']
            print_sample(last['step'],last['policy_time_s'],names,
                         np.array(last['robot_observation'][7:19]),np.array(last['target_rad']))
        print('Summary:',output/'summary.json')
        print('Complete trace:',output/'trace.csv')
        print('No motor commands were sent to physical hardware.')


if __name__=='__main__':
    main()
