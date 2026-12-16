#!/usr/bin/env python3
"""Separate, guarded standing test. Default is offline; no hardware opened.

--read-only: fresh sensor checks and unapplied proposals, no actuator writes.
--enable-motors: begins in IDLE, i initializes, r starts a bounded timed trial.
q/x/Ctrl+C disable torque and exit. Keep the robot secured in a load-bearing
support: faults and timeouts remove torque. This does not regulate supply amps.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import signal
import sys
import termios
import time
import tty
import numpy as np
import yaml
from guard_core import GuardFault, Limits, TargetGuard, body_imu, inverse_gravity, vector
from guard_config import NAMES, confirmed_calibration
from guard_keyboard import Keyboard, keyboard_test

DEFAULT_CAL='source/berkeley_humanoid_lite_lowlevel/scripts/motor/standing_preflight/standing_setup/calibration_standing.yaml'
DEFAULT_XML='source/berkeley_humanoid_lite_assets/data/robots/berkeley_humanoid/berkeley_humanoid_lite/mjcf/berkeley_humanoid_lite_biped.xml'


class Policy:
    def __init__(self, cfg, repo):
        import onnxruntime as ort
        self.cfg=cfg
        if (cfg['joints']!=NAMES or cfg['num_actions']!=12 or cfg['num_joints']!=12 or
            cfg['num_observations']!=45 or cfg['history_length']!=0 or cfg['action_indices']!=list(range(12))):
            raise ValueError('Unsupported policy order/shape/history')
        self.default=vector(cfg['default_joint_positions'],12,'policy default')
        self.scale=float(cfg['action_scale'])
        if not math.isfinite(self.scale) or self.scale<=0: raise ValueError('Invalid action scale')
        self.lower=np.broadcast_to(np.asarray(cfg['action_limit_lower'],dtype=float),(12,))
        self.upper=np.broadcast_to(np.asarray(cfg['action_limit_upper'],dtype=float),(12,))
        if not np.isfinite(self.lower).all() or not np.isfinite(self.upper).all() or np.any(self.lower>=self.upper):
            raise ValueError('Invalid policy action bounds')
        checkpoint=Path(cfg['policy_checkpoint_path']).expanduser()
        self.path=checkpoint if checkpoint.is_absolute() else repo/checkpoint
        self.session=ort.InferenceSession(str(self.path),providers=['CPUExecutionProvider'])
        inputs=self.session.get_inputs()
        if len(inputs)!=1 or inputs[0].shape!=[1,45] or inputs[0].type!='tensor(float)':
            raise ValueError('Unexpected ONNX input signature')
        self.key=inputs[0].name

    def propose(self, q, gyro, measured, velocity, previous):
        obs=np.concatenate([np.zeros(3),gyro,inverse_gravity(q),measured-self.default,
                            velocity,previous]).astype(np.float32)
        vector(obs,45,'policy observation')
        output=np.asarray(self.session.run(None,{self.key:obs[None,:]})[0])
        if output.shape!=(1,12): raise GuardFault('Unexpected ONNX output shape')
        raw=vector(output[0],12,'policy output')
        target=np.clip(raw,self.lower,self.upper)*self.scale+self.default
        return vector(target,12,'policy target'),obs

    def effective_action(self, target):
        # The guard changes applied targets. Feed back the effective commanded
        # action, not the discarded raw proposal; this differs from unguarded training.
        return (target-self.default)/self.scale


def resolve(repo, path):
    p=Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (repo/p).resolve()


def model_bounds(xml):
    import mujoco
    from guard_model import load_model
    model=load_model(xml)
    lower=[];upper=[]
    for name in NAMES:
        j=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name)
        if j<0 or model.jnt_type[j]!=mujoco.mjtJoint.mjJNT_HINGE or not model.jnt_limited[j]:
            raise ValueError(f'{name}: requires a named hinge with finite model limits')
        low,high=model.jnt_range[j]
        lower.append(float(low));upper.append(float(high))
    return np.array(lower),np.array(upper)


def table(positions, initial, proposal=None, sent=None):
    print('\nJoint                          measured  initial  proposal     sent (degrees)')
    for i,name in enumerate(NAMES):
        proposal_text='--' if proposal is None else f'{math.degrees(proposal[i]):+.2f}'
        sent_text='--' if sent is None else f'{math.degrees(sent[i]):+.2f}'
        print(f'{name:30s} {math.degrees(positions[i]):+8.2f} {math.degrees(initial[i]):+8.2f} '
              f'{proposal_text:>9s} {sent_text:>9s}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--config',default='configs/policy_biped_50hz.yaml')
    parser.add_argument('--calibration',default=os.environ.get('BHL_CALIBRATION',DEFAULT_CAL))
    parser.add_argument('--xml',default=DEFAULT_XML)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--read-only',action='store_true')
    modes.add_argument('--enable-motors',action='store_true')
    modes.add_argument('--keyboard-test',action='store_true')
    parser.add_argument('--port',default='/dev/ttyUSB0')
    parser.add_argument('--baud',type=int,default=115200)
    parser.add_argument('--seconds',type=float,default=60,help='Maximum live session duration; exit disables torque in powered mode')
    parser.add_argument('--policy-seconds',type=float,default=10,help='Maximum policy trial, INCLUDING the 5 s blend; ends by disabling torque')
    parser.add_argument('--sensor-to-body',type=float,nargs=4,default=[1,0,0,0])
    args=parser.parse_args()
    if not math.isfinite(args.seconds) or not 1<=args.seconds<=300: parser.error('seconds must be 1..300')
    if not math.isfinite(args.policy_seconds) or not 1<=args.policy_seconds<=30: parser.error('policy-seconds must be 1..30')
    if args.keyboard_test:
        keyboard_test();return
    repo=args.repo.expanduser().resolve();cfg_path=resolve(repo,args.config)
    cal_path=resolve(repo,args.calibration);xml=resolve(repo,args.xml)
    offsets,mapping=confirmed_calibration(cal_path)
    cfg=yaml.safe_load(cfg_path.read_text()); policy=Policy(cfg,repo)
    for key, expected in [('joint_kp',20.0),('joint_kd',2.0)]:
        values=np.broadcast_to(np.asarray(cfg[key],dtype=float),(12,))
        if not np.isfinite(values).all() or not np.allclose(values,expected):
            raise ValueError(f'{key} differs from the guarded hardware gains; review the configuration')
    limits=Limits(nominal_dt=float(cfg['policy_dt']));limits.validate()
    if not math.isclose(limits.nominal_dt,.02): raise ValueError('This test configuration expects a 50 Hz policy')
    lower,upper=model_bounds(xml)
    guard=TargetGuard(policy.default,lower,upper,NAMES,limits)
    mount=vector(args.sensor_to_body,4,'mount')
    if np.linalg.norm(mount)<1e-9: raise ValueError('Invalid mount quaternion')
    mount=mount/np.linalg.norm(mount)
    # Offline inference and shape validation before any hardware resources open.
    policy.propose(np.array([1.,0,0,0]),np.zeros(3),policy.default,np.zeros(12),np.zeros(12))
    print('Calibration:',cal_path)
    print('Policy:',policy.path)
    print('Model bounds:',xml,'(software limits; physical limits still require verification)')
    print('Guard settings:',asdict(limits))
    print('Sensor-to-body:',mount)
    print('No supply-current sensor or 4 A software current limit is available.')
    if not(args.read_only or args.enable_motors):
        print('CHECK PASSED: offline inference/config/bounds valid. No CAN or serial opened.')
        return
    if args.enable_motors and not sys.stdin.isatty(): raise ValueError('Powered test requires an interactive terminal')
    out=repo/'guarded_standing_logs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(filename=out/'events.log',level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',force=True)
    metadata=dict(config=cfg,limits=asdict(limits),calibration=str(cal_path),
        calibration_sha256=hashlib.sha256(cal_path.read_bytes()).hexdigest(),
        checkpoint_sha256=hashlib.sha256(policy.path.read_bytes()).hexdigest(),
        model=str(xml),model_sha256=hashlib.sha256(xml.read_bytes()).hexdigest(),
        joint_lower_rad=lower.tolist(),joint_upper_rad=upper.tolist(),mount=mount.tolist(),
        actuator_gains=dict(kp=20,kd=2,ki=0,torque_limit=4),
        previous_action='effective transmitted target normalized by action_scale in active policy mode',
        electrical_current_not_measured=True)
    print('Logs:',out,flush=True)
    def signal_stop(signum,frame):
        logging.warning('Stop signal %s',signum)
        raise KeyboardInterrupt
    for signame in ('SIGINT','SIGTERM','SIGHUP','SIGTSTP'):
        if hasattr(signal,signame): signal.signal(getattr(signal,signame),signal_stop)
    from guard_io import Hardware
    hw=None;saved_terminal=None;trace=None
    filter_originals=[]
    try:
        if args.enable_motors:
            saved_terminal=termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        keyboard=Keyboard()
        hw=Hardware(mapping,offsets,args.port,args.baud,writable=args.enable_motors)
        # Let the serial stream synchronize; no non-IDLE motor modes used here.
        deadline=time.monotonic()+3
        while 'quat' not in hw.values or 'gyro' not in hw.values:
            hw.poll_imu()
            startup_keys=keyboard.poll() if args.enable_motors else ''
            if 'q' in startup_keys or 'x' in startup_keys: return
            if time.monotonic()>deadline: raise GuardFault('IMU startup timed out')
            time.sleep(.002)
        if args.enable_motors:
            metadata['firmware']=hw.prepare()
            # Capture every original value before changing any filter.
            for index,(channel,motor,_,_,name) in enumerate(mapping):
                hw.status(index, hw.IDLE)
                original,_=hw.read(channel,motor,0x128)
                if not 0 < original <= 1:
                    raise GuardFault(f'Invalid original filter for {name}: {original}')
                filter_originals.append(dict(index=index,channel=channel,
                    motor=motor,name=name,alpha=original))
            (out/'original_velocity_filters.json').write_text(
                json.dumps(filter_originals,indent=2))
            for entry in filter_originals:
                hw.status(entry['index'], hw.IDLE)
                hw.write_float(entry['channel'],entry['motor'],0x128,0.05)
            metadata['temporary_velocity_filter_alpha']=0.05
            metadata['hold_only']=True
            print('FILTERED HOLD TEST: alpha=0.05; r is disabled.',flush=True)
            print('TORQUE DISABLED. i=slow initial pose; r=guarded policy trial; q/x/Ctrl+C=IDLE and exit.',flush=True)
            print(f'Trial ends by REMOVING TORQUE after {args.policy_seconds:g}s; session also ends at {args.seconds:g}s. Keep load-bearing support attached.',flush=True)
        else:
            for i in range(12):
                if hw.status(i) not in (0,1): raise GuardFault('Read-only test requires motors already disabled/IDLE')
            print('READ-ONLY: no motor writes. Proposals are unapplied.',flush=True)
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
        trace=(out/'trace.jsonl').open('x',buffering=1)
        started=time.monotonic();last_print=0.;previous=np.zeros(12);policy_started=None;iteration=0
        while time.monotonic()-started<args.seconds:
            cycle=time.monotonic();keys=keyboard.poll() if args.enable_motors else ''
            if 'q' in keys or 'x' in keys:
                logging.info('Keyboard stop');break
            if policy_started is not None and cycle-policy_started>=args.policy_seconds:
                logging.info('Timed policy trial complete');print('Timed trial complete; disabling torque.',flush=True);break
            positions,velocities,pt,vt=hw.sample()
            q,gyro,qt,gt=hw.imu_sample();q,gyro=body_imu(q,gyro,mount)
            now=time.monotonic()
            guard.check_feedback(now,positions,velocities,pt,vt,q,gyro,qt,gt)
            expected=hw.POSITION if guard.state in ('INITIALIZING','HOLD','BLENDING','POLICY') else hw.IDLE
            if args.enable_motors: hw.status(iteration%12,expected)
            # Called immediately before mode/target sends, not just at loop start.
            def check_send():
                nq,ng,nqt,ngt=hw.imu_sample();nq,ng=body_imu(nq,ng,mount)
                current=time.monotonic()
                if current-cycle>limits.max_cycle_s: raise GuardFault('Control cycle exceeded deadline')
                guard.check_feedback(current,positions,velocities,pt,vt,nq,ng,nqt,ngt)
            if args.enable_motors and 'i' in keys and guard.state=='DISABLED':
                check_send()
                guard.begin_initial(positions,time.monotonic())
                hw.enable_position(positions,check_send)
                guard.last_time=time.monotonic()
                logging.info('Position mode enabled at measured pose; initialization started')
            guard.update_ready(positions,velocities,time.monotonic())
            if args.enable_motors and 'r' in keys:
                print('HOLD-ONLY TEST: policy activation disabled.',flush=True)
            if False:  # Preserve policy code but prohibit entry in this test.
                if guard.begin_policy(time.monotonic()):
                    policy_started=time.monotonic();previous[:]=0
                    logging.info('Policy blend started')
                    print('POLICY BLEND STARTED: bounded targets; timed shutdown active.',flush=True)
                else: print('r refused: initial target must be reached within 8 deg and settled for 1 s.',flush=True)
            proposal=None;obs=None;sent=None
            if args.read_only or guard.state in ('HOLD','BLENDING','POLICY'):
                prior=previous if guard.state in ('BLENDING','POLICY') else np.zeros(12)
                proposal,obs=policy.propose(q,gyro,positions,velocities,prior)
            if guard.state in ('INITIALIZING','HOLD','BLENDING','POLICY'):
                check_send()
                sent=guard.next_target(time.monotonic(),positions,proposal)
                hw.targets(sent,check_send)
                if guard.state in ('BLENDING','POLICY'): previous=policy.effective_action(sent)
            # The read-only path also rejects cycle overruns rather than reporting healthy timing.
            if time.monotonic()-cycle>limits.max_cycle_s: raise GuardFault('Cycle overrun after I/O/inference')
            record=dict(t=time.monotonic()-started,state=guard.state,ready=guard.ready,
                blend=guard.alpha,rate_limited=guard.rate_limited,positions=positions.tolist(),
                velocities=velocities.tolist(),quaternion=q.tolist(),gyro=gyro.tolist(),
                proposal=None if proposal is None else proposal.tolist(),
                sent=None if sent is None else sent.tolist(),
                policy_observation=None if obs is None else obs.tolist(),
                feedback_max_age_s=float(time.monotonic()-min(np.min(pt),np.min(vt),qt,gt)),
                bad_checksums=hw.decoder.bad_checksum,cycle_ms=1000*(time.monotonic()-cycle))
            trace.write(json.dumps(record,allow_nan=False)+'\n')
            if time.monotonic()-last_print>=1:
                last_print=time.monotonic()
                print(f'STATE={guard.state} ready_for_r={guard.ready} blend={guard.alpha:.2f} '
                      f'rate_limited={guard.rate_limited} cycle={record["cycle_ms"]:.1f}ms',flush=True)
                if guard.state=='HOLD' or args.read_only: table(positions,policy.default,proposal,sent)
            iteration+=1
            time.sleep(max(0,limits.nominal_dt-(time.monotonic()-cycle)))
        logging.info('Session ending; no automatic restart')
    except KeyboardInterrupt:
        print('Stop requested; disabling torque.',flush=True);logging.info('Signal/keyboard stop')
    except BaseException as exc:
        logging.exception('FAULT: %s',exc)
        print(f'FAULT: {exc}; disabling torque. No automatic restart.',flush=True)
        raise
    finally:
        # Ignore repeated terminal stop signals while making bounded IDLE attempts.
        for signame in ('SIGINT','SIGTERM','SIGHUP','SIGTSTP'):
            if hasattr(signal,signame): signal.signal(getattr(signal,signame),signal.SIG_IGN)
        try:
            if hw is not None:
                try:
                    if filter_originals:
                        failures=hw.idle_all()
                        for failure in failures:
                            print('IDLE SEND ERROR: '+failure,flush=True)
                        for entry in filter_originals:
                            try:
                                # Wait briefly for confirmed IDLE before restoration.
                                deadline=time.monotonic()+0.25
                                while True:
                                    mode=hw.status(entry['index'])
                                    if mode==hw.IDLE:
                                        break
                                    if time.monotonic()>=deadline:
                                        raise GuardFault(f'Mode remains {mode:#x}')
                                    time.sleep(0.005)
                                hw.write_float(entry['channel'],entry['motor'],
                                               0x128,entry['alpha'])
                                print('FILTER RESTORED: '+entry['name'],flush=True)
                            except Exception as exc:
                                print('RESTORE FAILED: '+entry['name']+
                                      ': '+str(exc)+
                                      '; do not enable motors; originals are in the log.',
                                      flush=True)
                finally:
                    hw.close()
        finally:
            if trace is not None: trace.close()
            if saved_terminal is not None: termios.tcsetattr(sys.stdin,termios.TCSADRAIN,saved_terminal)
            print('Logs:',out,flush=True)


if __name__=='__main__':
    main()
