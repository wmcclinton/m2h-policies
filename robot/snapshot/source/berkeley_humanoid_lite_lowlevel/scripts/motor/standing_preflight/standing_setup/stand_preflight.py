#!/usr/bin/env python3
"""Evaluate zero-command standing policy WITHOUT actuating the robot.

Default: offline neutral-pose inference. --live reads IMU + both CAN buses.
The only transmitted CAN frames are Recoil SDO reads of measured position and
velocity. No mode, gain, torque, target, heartbeat, or configuration writes.
This utility never imports Humanoid. Stop other CAN/IMU applications first.
The existing walking policy may step even at zero velocity; preflight is not a
balance test. 'Proposed' targets are NEVER sent. Previous policy action is zero
for each independent sample, since no proposed action was applied to hardware.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
import math
import json
from datetime import datetime, timezone
import struct
import time

import numpy as np
import yaml
from verify_imu import Decoder, attitude, vector

HERE = Path(__file__).resolve().parent
FORMULA = 'q_rad = direction * measured_position_rad - offset_rad'
LABELS = ('hip_roll', 'hip_yaw', 'hip_pitch', 'knee_pitch', 'ankle_pitch', 'ankle_roll')
NAMES = [f'leg_{side}_{label}_joint' for side in ('left','right') for label in LABELS]


def quat_multiply(a, b):
    w,x,y,z = a; v,i,j,k = b
    return np.array([w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
                     w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v])


def rotate(q, v):
    w = q[0]; u = q[1:]
    return v + 2*w*np.cross(u,v) + 2*np.cross(u,np.cross(u,v))


def robot_imu(q_sensor_world, gyro_sensor_dps, sensor_to_body):
    norm = np.linalg.norm(q_sensor_world)
    if not .9 <= norm <= 1.1:
        raise ValueError(f'Invalid quaternion norm {norm}')
    q = q_sensor_world / norm
    inverse_mount = sensor_to_body * np.array([1,-1,-1,-1])
    q_body_world = quat_multiply(q, inverse_mount)
    gyro_body_rps = rotate(sensor_to_body, np.radians(gyro_sensor_dps))
    return q_body_world, gyro_body_rps


def load_calibration(path):
    doc = yaml.safe_load(path.read_text())
    offsets = np.asarray(doc['position_offsets'], dtype=float)
    if offsets.shape != (12,) or not np.isfinite(offsets).all():
        raise ValueError('Calibration must provide 12 finite radian offsets.')
    mapping = []
    for side, start in [('left',0),('right',6)]:
        meta = doc[f'{side}_leg_tuner']
        if meta.get('units') != 'radians' or meta.get('formula') != FORMULA:
            raise ValueError(f'{side}: invalid calibration units/formula')
        channel = meta['can_channel']
        if channel != ('can0' if side == 'left' else 'can1'):
            raise ValueError(f'{side}: expected can0/can1 routing, found {channel}')
        entries = meta['joint_mapping']
        if len(entries) != 6:
            raise ValueError(f'{side}: expected six joint mappings')
        for expected, entry in zip(range(start,start+6), entries):
            name, motor, sign, index = entry
            if name != NAMES[expected] or index != expected or sign not in (-1,1):
                raise ValueError(f'Unexpected joint order/sign/index: {entry}')
            if not isinstance(motor,int) or not 1 <= motor <= 127:
                raise ValueError(f'Invalid CAN ID: {motor}')
            mapping.append((channel,motor,sign,index,name))
    if len({(m[0],m[1]) for m in mapping}) != 12:
        raise ValueError('Duplicate CAN IDs on the same bus')
    return offsets, mapping


class Policy:
    def __init__(self, config, repo):
        import onnxruntime as ort
        self.cfg = yaml.safe_load(config.read_text())
        cfg = self.cfg
        if (cfg['num_joints'] != 12 or cfg['num_actions'] != 12 or
                cfg['num_observations'] != 45 or cfg['history_length'] != 0 or
                cfg['joints'] != NAMES or cfg['action_indices'] != list(range(12))):
            raise ValueError('Expected the available 12-joint, 45-observation, history=0 biped policy.')
        self.default = np.asarray(cfg['default_joint_positions'],dtype=np.float32)
        if self.default.shape != (12,) or not np.isfinite(self.default).all():
            raise ValueError('Invalid policy default pose')
        checkpoint = Path(cfg['policy_checkpoint_path'])
        if not checkpoint.is_absolute(): checkpoint = repo/checkpoint
        self.checkpoint = checkpoint.resolve()
        self.session = ort.InferenceSession(str(self.checkpoint), providers=['CPUExecutionProvider'])
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].shape != [1,45] or inputs[0].type != 'tensor(float)':
            raise ValueError(f'Unexpected policy input signature: {[(i.name,i.shape,i.type) for i in inputs]}')
        self.key = inputs[0].name

    def propose(self, q_body_world, gyro_body_rps, positions, velocities):
        # Match RlController.update() ordering, force commands zero EVERY call.
        inverse = q_body_world*np.array([1,-1,-1,-1])
        gravity = rotate(inverse,np.array([0.,0.,-1.]))
        obs = np.concatenate([np.zeros(3),gyro_body_rps,gravity,
                              positions-self.default,velocities,np.zeros(12)]).astype(np.float32)
        if obs.shape != (45,) or not np.isfinite(obs).all():
            raise ValueError('Invalid policy observation')
        result = np.asarray(self.session.run(None,{self.key:obs[None,:]})[0])
        if result.shape != (1,12) or not np.isfinite(result).all():
            raise ValueError(f'Invalid policy output shape/values: {result.shape}')
        actions = np.clip(result[0],self.cfg['action_limit_lower'],self.cfg['action_limit_upper'])
        proposed = actions*self.cfg['action_scale']+self.default
        return proposed, gravity, obs


class ReadOnlyCAN:
    def __init__(self, channel, ids):
        import can
        self.can = can
        self.bus = can.Bus(interface='socketcan',channel=channel,receive_own_messages=False,
                           can_filters=[{'can_id':(11<<7)|i,'can_mask':0x7ff,'extended':False} for i in ids])

    def read(self, motor, register, timeout=.025):
        if register not in (0x060,0x054):
            raise ValueError('Only measured position/velocity reads are supported')
        deadline = time.monotonic()+timeout
        while self.bus.recv(timeout=0) is not None:
            if time.monotonic() >= deadline:
                raise RuntimeError('Continuous SDO traffic: stop other CAN programs')
        self.bus.send(self.can.Message(arbitration_id=(12<<7)|motor,is_extended_id=False,
                                      data=struct.pack('<BH',0x40,register)),timeout=timeout)
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            msg = self.bus.recv(timeout=max(0,deadline-time.monotonic()))
            if msg is None: break
            if (msg.arbitration_id == (11<<7)|motor and not msg.is_extended_id and
                    not msg.is_remote_frame and not msg.is_error_frame and len(msg.data)==4):
                value = struct.unpack('<f',msg.data)[0]
                if math.isfinite(value): return value
                break
        raise RuntimeError(f'No valid SDO reply: motor={motor}, register=0x{register:03x}')

    def close(self): self.bus.shutdown()


class ImuStream:
    def __init__(self, port, baud):
        import serial
        self.serial = serial.Serial(port=None,baudrate=baud,timeout=0,exclusive=True)
        self.serial.dtr=False; self.serial.rts=False; self.serial.port=port
        self.serial.open()
        self.decoder = Decoder()
        self.values, self.times = {}, {}

    def poll(self):
        # Bound work under a noisy or continuously active serial stream.
        chunk = self.serial.read(min(self.serial.in_waiting,8192))
        now = time.monotonic()
        for name,value in self.decoder.feed(chunk):
            self.values[name]=value; self.times[name]=now

    def snapshot(self,max_age):
        now=time.monotonic()
        for name in ('gyro','quat'):
            if name not in self.times or now-self.times[name] > max_age:
                raise RuntimeError(f'IMU {name} missing/stale; no policy inference')
        return self.values['quat'].copy(),self.values['gyro'].copy()

    def close(self): self.serial.close()


def report(mapping, positions, proposed, gravity, gyro, initial):
    print('\nCOMMANDS=[0, 0, 0]; PREVIOUS ACTION=ZERO; NO TARGETS SENT')
    print('Body gyro rad/s:',vector(gyro),' projected gravity:',vector(gravity))
    print('All angles below are calibrated joint angles in DEGREES, not raw motor angles.')
    print('Joint                         bus   ID sign measured   initial  proposal  init_err  step_now step_init')
    for i,(channel,motor,sign,_,name) in enumerate(mapping):
        values = (positions[i], initial[i], proposed[i], positions[i]-initial[i],
                  proposed[i]-positions[i], proposed[i]-initial[i])
        print(f'{name:29s} {channel} {motor:2d} {sign:+d} ' +
              ' '.join(f'{math.degrees(v):+9.2f}' for v in values))
    print('init_err = measured - initial; step_now = proposal - measured; '
          'step_init = proposal - initial.')
    for label, delta in [('Initial-pose error', positions-initial),
                         ('Proposed change from measured pose', proposed-positions),
                         ('Proposed change from initial target', proposed-initial)]:
        index = int(np.argmax(np.abs(delta)))
        print(f'Largest {label}: {mapping[index][4]} {math.degrees(delta[index]):+.2f} deg')
    print('These differences are diagnostic, not a prediction of supply current or a safety pass.')


def save_transition(args, policy, offsets, mapping, positions, velocities,
                    proposed, gravity, gyro, obs, live):
    output = args.output or Path('policy_transition_' +
               datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '.json')
    rows = []
    for channel, motor, sign, index, name in mapping:
        q, initial, target = (float(positions[index]), float(policy.default[index]),
                              float(proposed[index]))
        rows.append(dict(name=name, bus=channel, can_id=motor, sign=sign,
            offset_rad=float(offsets[index]), measured_rad=q, initial_rad=initial,
            proposed_rad=target, measured_deg=math.degrees(q),
            initial_deg=math.degrees(initial), proposed_deg=math.degrees(target),
            initial_error_deg=math.degrees(q-initial),
            proposed_step_from_measured_deg=math.degrees(target-q),
            proposed_step_from_initial_deg=math.degrees(target-initial)))
    doc = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        mode='live_sensor_snapshot' if live else 'synthetic_initial_pose',
        motors_commanded=False, commands=[0,0,0], previous_action=[0]*12,
        note='One independent inference. Not a closed-loop rollout or current prediction. '
             'Live comparison represents startup only if the measured pose matches the actual startup pose.',
        checkpoint=str(policy.checkpoint), config=str(args.config.resolve()),
        calibration=str(args.calibration.resolve()), sensor_to_body=args.sensor_to_body,
        gyro_body_rad_s=np.asarray(gyro).tolist(), projected_gravity=np.asarray(gravity).tolist(),
        joint_velocity_rad_s=np.asarray(velocities).tolist(),
        observation_order='commands3, body_gyro3, projected_gravity3, joint_position_minus_default12, joint_velocity12, previous_action12',
        observation=np.asarray(obs).tolist(), joints=rows)
    # Exclusive creation prevents accidental loss of earlier diagnostic snapshots.
    with output.expanduser().open('x') as f:
        json.dump(doc,f,indent=2,allow_nan=False)
        f.write('\n')
    print('Snapshot saved:', output.expanduser().resolve())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=HERE.parent,help='Berkeley-Humanoid-Lite repository root')
    parser.add_argument('--config',type=Path,default=HERE/'policy_standing.yaml')
    parser.add_argument('--calibration',type=Path,default=HERE/'calibration_standing.yaml')
    parser.add_argument('--live',action='store_true',help='Read actual sensors; still sends no actuator commands')
    parser.add_argument('--port',default='/dev/ttyUSB0')
    parser.add_argument('--baud',type=int,default=115200)
    parser.add_argument('--seconds',type=float,default=20.)
    parser.add_argument('--max-age',type=float,default=.2,help='Diagnostic freshness threshold in seconds')
    parser.add_argument('--sensor-to-body',type=float,nargs=4,default=[1,0,0,0],metavar=('W','X','Y','Z'),
                        help='Rotation taking sensor-frame vectors into body frame; identity is UNVERIFIED default')
    parser.add_argument('--first-policy-targets',action='store_true',
                        help='Capture one valid sample, report initial/first-target differences, save JSON and exit')
    parser.add_argument('--output',type=Path,help='New JSON snapshot filename (requires --first-policy-targets)')
    args=parser.parse_args()
    if args.output and not args.first_policy_targets:
        parser.error('--output requires --first-policy-targets')
    if args.seconds<=0 or args.max_age<=0: parser.error('seconds and max-age must be positive')
    mount=np.asarray(args.sensor_to_body,dtype=float)
    if not np.isfinite(mount).all() or np.linalg.norm(mount)<1e-6: parser.error('Invalid mounting quaternion')
    mount/=np.linalg.norm(mount)
    offsets,mapping=load_calibration(args.calibration)
    policy=Policy(args.config,args.repo.expanduser().resolve())
    print('Checkpoint:',policy.checkpoint)
    print('Calibration:',args.calibration)
    print('Read-only diagnostic; previous action=zero for independent, unapplied proposals.')
    print('Sensor-to-body quaternion:',mount,'(physical mounting must be checked)')
    if not args.live:
        pos=policy.default.copy()
        proposed,gravity,obs=policy.propose(np.array([1.,0,0,0]),np.zeros(3),pos,np.zeros(12))
        report(mapping,pos,proposed,gravity,np.zeros(3),policy.default)
        if args.first_policy_targets:
            save_transition(args,policy,offsets,mapping,pos,np.zeros(12),proposed,gravity,np.zeros(3),obs,False)
        print('\nOFFLINE MODEL CHECK ONLY: no IMU or CAN opened; this does not demonstrate balance.')
        return
    with ExitStack() as stack:
        imu=ImuStream(args.port,args.baud); stack.callback(imu.close)
        buses={}
        for channel in ('can0','can1'):
            buses[channel]=ReadOnlyCAN(channel,[j[1] for j in mapping if j[0]==channel])
            stack.callback(buses[channel].close)
        started=time.monotonic(); last_print=0.; success=0; failed=0
        while time.monotonic()-started<args.seconds:
            cycle=time.monotonic()
            try:
                imu.poll()
                positions=np.zeros(12); velocities=np.zeros(12)
                for channel,motor,sign,index,name in mapping:
                    positions[index]=sign*buses[channel].read(motor,0x060)-offsets[index]
                    velocities[index]=sign*buses[channel].read(motor,0x054)
                    imu.poll()
                if time.monotonic()-cycle>args.max_age:
                    raise RuntimeError('CAN sample sweep too slow; skipping policy inference')
                q,gyro=imu.snapshot(args.max_age)
                q,gyro=robot_imu(q,gyro,mount)
                proposed,gravity,obs=policy.propose(q,gyro,positions,velocities)
                success+=1
                if args.first_policy_targets:
                    report(mapping,positions,proposed,gravity,gyro,policy.default)
                    save_transition(args,policy,offsets,mapping,positions,velocities,
                                    proposed,gravity,gyro,obs,True)
                    print(f'One valid sensor sample evaluated; preceding skipped samples={failed}. No motor commands sent.')
                    return
                if time.monotonic()-last_print>=1.:
                    report(mapping,positions,proposed,gravity,gyro,policy.default)
                    print(f'IMU bad checksums={imu.decoder.bad_checksum}; '
                          f'sweep+inference={1000*(time.monotonic()-cycle):.1f}ms')
                    last_print=time.monotonic()
            except RuntimeError as error:
                failed+=1
                if time.monotonic()-last_print>=1.:
                    print('NOT READY:',error,flush=True); last_print=time.monotonic()
            time.sleep(max(0,policy.cfg['policy_dt']-(time.monotonic()-cycle)))
        print(f'\nCompleted read-only check: inferences={success}, skipped={failed}. No motor commands sent.')
        if not success: raise RuntimeError('No complete healthy sensor sample was evaluated')


if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('\nStopped; no motor modes were changed.')
