#!/usr/bin/env python3
"""Live IMU orientation viewer. No CAN, policy, calibration writes or dynamics.
The model's joint angles are fixed at the initial pose; only its floating-base
orientation follows the sensor. Identity sensor-to-body mounting is unverified.
"""
import argparse
from collections import Counter
import math
import os
from pathlib import Path
import struct
import tempfile
import time
import xml.etree.ElementTree as ET
import numpy as np

NAMES = {0x51: 'accel', 0x52: 'gyro', 0x53: 'euler', 0x59: 'quat'}


class Decoder:
    def __init__(self):
        self.buffer = bytearray()
        self.bad_checksum = 0
        self.discarded = 0
        self.frames = Counter()

    def feed(self, chunk):
        self.buffer.extend(chunk)
        decoded = []
        while self.buffer:
            start = self.buffer.find(b'\x55')
            if start < 0:
                self.discarded += len(self.buffer)
                self.buffer.clear()
                break
            self.discarded += start
            del self.buffer[:start]
            if len(self.buffer) < 11:
                break
            frame = bytes(self.buffer[:11])
            if (sum(frame[:10]) & 255) != frame[10]:
                self.bad_checksum += 1
                self.discarded += 1
                del self.buffer[0]
                continue
            del self.buffer[:11]
            kind = frame[1]
            self.frames[kind] += 1
            raw = np.array(struct.unpack('<hhhh', frame[2:10]), dtype=float)
            if kind == 0x51:
                value = raw[:3] * (16.0 / 32768.0)
            elif kind == 0x52:
                value = raw[:3] * (2000.0 / 32768.0)
            elif kind == 0x53:
                value = raw[:3] * (180.0 / 32768.0)  # roll, pitch, yaw
            elif kind == 0x59:
                value = raw / 32768.0
            else:
                continue
            decoded.append((NAMES[kind], value))
        return decoded


def attitude(quaternion):
    norm = float(np.linalg.norm(quaternion))
    if not math.isfinite(norm) or not .9 <= norm <= 1.1:
        return norm, None, None
    w, x, y, z = quaternion / norm
    rpy = np.degrees([
        math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
        math.asin(float(np.clip(2*(w*y-z*x), -1, 1))),
        math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)),
    ])
    # R(q)^T [0,0,-1], expressed in SENSOR coordinates, not robot coordinates.
    gravity = np.array([2*(w*y-x*z), -2*(y*z+w*x), -(1-2*(x*x+y*y))])
    return norm, rpy, gravity


def vector(values):
    return '[' + ', '.join(f'{v:+.4f}' for v in values) + ']'


def load_model(xml, meshdir=None):
    import mujoco
    if not xml.is_file():
        raise FileNotFoundError(f"MJCF not found: {xml}\nPlace the script in the repo root or use --xml.")
    try:
        if meshdir is None:
            return mujoco.MjModel.from_xml_path(str(xml))
    except ValueError as error:
        # Only repair asset lookup. Other model compilation failures must surface.
        if not any(word in str(error).lower() for word in ("opening file", "not found", "could not open")):
            raise
        print(f"Native asset lookup failed; resolving mesh paths: {error}")
    tree = ET.parse(xml)
    root = tree.getroot()
    compiler = root.find("compiler")
    if compiler is not None and compiler.get("strippath", "false").lower() == "true":
        raise ValueError("Resolve mesh paths in the MJCF first: compiler strippath=true is unsupported here.")
    directories = [meshdir.resolve()] if meshdir else []
    if compiler is not None:
        directory = compiler.get("meshdir", compiler.get("assetdir", ""))
        directories.append((xml.parent / directory).resolve())
    directories.extend([xml.parent, xml.parent.parent / "meshes"])
    for mesh in root.findall(".//asset/mesh"):
        filename = mesh.get("file")
        if not filename:
            continue
        original = Path(filename)
        exact = {((d / original).resolve()) for d in directories if (d / original).is_file()}
        if original.is_absolute() and original.is_file():
            exact = {original.resolve()}
        if not exact:
            exact = {(d / original.name).resolve() for d in directories if (d / original.name).is_file()}
        if len(exact) != 1:
            raise FileNotFoundError(f"Cannot uniquely resolve mesh {filename!r}. Use --meshdir /actual/mesh/folder.")
        mesh.set("file", str(exact.pop()))
    # Keep includes and non-mesh assets relative to the ORIGINAL XML folder.
    # Only file paths are changed; bodies, joint frames, axes and meshes are not.
    fd, temporary = tempfile.mkstemp(prefix=".tuner_model_", suffix=".xml", dir=xml.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(ET.tostring(root, encoding="unicode"))
        return mujoco.MjModel.from_xml_path(temporary)
    finally:
        os.unlink(temporary)


LABELS = ('hip_roll','hip_yaw','hip_pitch','knee_pitch','ankle_pitch','ankle_roll')
JOINT_NAMES = [f'leg_{side}_{name}_joint' for side in ('left','right') for name in LABELS]
INITIAL = np.array([0,0,-.2,.4,-.3,0]*2, dtype=float)
MODEL_PATH = 'source/berkeley_humanoid_lite_assets/data/robots/berkeley_humanoid/berkeley_humanoid_lite/mjcf/berkeley_humanoid_lite_biped.xml'


def multiply(a, b):
    w,x,y,z = a; v,i,j,k = b
    return np.array([w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
                     w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v])


def body_orientation(sensor_q, mount):
    norm = np.linalg.norm(sensor_q)
    if not np.isfinite(norm) or not .9 <= norm <= 1.1:
        raise ValueError(f'Invalid quaternion norm: {norm}')
    return multiply(sensor_q/norm, mount*np.array([1,-1,-1,-1]))


def heading_inverse(q):
    w,x,y,z = q
    yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    return np.array([math.cos(yaw/2),0,0,-math.sin(yaw/2)])


def model_addresses(model):
    import mujoco
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(free) != 1:
        raise ValueError('Expected exactly one floating-base joint in the biped MJCF')
    root_body = int(model.jnt_bodyid[free[0]])
    if model.body_parentid[root_body] != 0:
        raise ValueError('Floating base must be a direct child of the world')
    addresses = []
    for name in JOINT_NAMES:
        joint = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name)
        if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f'Missing expected hinge joint: {name}')
        addresses.append(int(model.jnt_qposadr[joint]))
    return int(model.jnt_qposadr[free[0]]), addresses


def apply_orientation(model, data, base, addresses, quat, lift):
    import mujoco
    data.qpos[:] = model.qpos0
    data.qpos[addresses] = INITIAL
    data.qpos[base+2] += lift
    data.qpos[base+3:base+7] = quat
    data.qvel[:] = 0
    data.ctrl[:] = 0
    mujoco.mj_forward(model,data)  # Kinematic display only: never mj_step.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--xml',type=Path,help='Override biped model XML')
    parser.add_argument('--meshdir',type=Path)
    parser.add_argument('--port',default='/dev/ttyUSB0')
    parser.add_argument('--baud',type=int,default=115200)
    parser.add_argument('--stale',type=float,default=.2)
    parser.add_argument('--seconds',type=float,default=0,help='0 means until window closes or Ctrl+C')
    parser.add_argument('--lift',type=float,default=.3,help='Display-only height added to XML base position')
    parser.add_argument('--absolute-heading',action='store_true',help='Show sensor world yaw without initial heading alignment')
    parser.add_argument('--sensor-to-body',type=float,nargs=4,default=[1,0,0,0],metavar=('W','X','Y','Z'),
                        help='Quaternion rotating sensor vectors into robot body coordinates')
    args = parser.parse_args()
    if not math.isfinite(args.stale) or args.stale <= 0 or not math.isfinite(args.seconds) or args.seconds < 0 or not math.isfinite(args.lift):
        parser.error('Invalid stale/seconds/lift value')
    mount = np.array(args.sensor_to_body,dtype=float)
    if not np.isfinite(mount).all() or np.linalg.norm(mount)<1e-9:
        parser.error('Invalid sensor-to-body quaternion')
    mount /= np.linalg.norm(mount)
    import mujoco
    import mujoco.viewer
    import serial
    xml = (args.xml or args.repo.expanduser()/MODEL_PATH).expanduser().resolve()
    model = load_model(xml,args.meshdir)
    data = mujoco.MjData(model)
    base, addresses = model_addresses(model)
    apply_orientation(model,data,base,addresses,np.array([1.,0,0,0]),args.lift)
    print('IMU VIEWER ONLY: no CAN, no motor commands, no policy; fixed joint angles.')
    print('Model:',xml)
    print('Mount (w,x,y,z):',mount,'-- physical mounting alignment still needs checking.')
    print('Heading:', 'absolute sensor heading' if args.absolute_heading else 'first valid yaw removed; roll/pitch are NOT zeroed')
    print('Marker above base: GREEN=fresh valid quaternion and gyro; RED=waiting/stale/invalid.')
    print('Pose freezes on stale/invalid orientation. Close viewer or Ctrl+C to stop.')
    port = serial.Serial(port=None,baudrate=args.baud,timeout=0,exclusive=True)
    port.dtr=False; port.rts=False; port.port=args.port
    decoder=Decoder(); values={}; times={}; heading=None
    last_print=0.; last_status=None; shown=np.array([1.,0,0,0])
    started=time.monotonic()
    try:
        port.open()
        with mujoco.viewer.launch_passive(model,data) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = data.qpos[base:base+3]
                viewer.cam.lookat[2] -= .15
                viewer.cam.distance=1.6
                viewer.cam.azimuth=135
                viewer.cam.elevation=-15
            while viewer.is_running() and (args.seconds==0 or time.monotonic()-started<args.seconds):
                cycle=time.monotonic()
                chunk=port.read(min(port.in_waiting,8192))
                now=time.monotonic()
                for name,value in decoder.feed(chunk):
                    values[name]=value; times[name]=now
                age=now-times.get('quat',float('-inf'))
                gyro_age=now-times.get('gyro',float('-inf'))
                status='WAITING FOR QUATERNION'; body=None
                if 'quat' in values:
                    try:
                        body=body_orientation(values['quat'],mount)
                        if age>args.stale:
                            status='STALE QUATERNION: POSE FROZEN'
                        else:
                            if heading is None:
                                heading=np.array([1.,0,0,0]) if args.absolute_heading else heading_inverse(body)
                            shown=multiply(heading,body)
                            status='LIVE' if gyro_age<=args.stale else 'QUAT LIVE / GYRO MISSING OR STALE'
                    except ValueError:
                        status='INVALID QUATERNION: POSE FROZEN'
                with viewer.lock():
                    apply_orientation(model,data,base,addresses,shown,args.lift)
                    scene=viewer.user_scn
                    scene.ngeom=1
                    marker=data.qpos[base:base+3].copy(); marker[2]+=.4
                    color=[0.1,.9,.1,1] if status=='LIVE' else [1,.1,.1,1]
                    mujoco.mjv_initGeom(scene.geoms[0],mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([.025,0,0]),marker,np.eye(3).ravel(),np.array(color,dtype=np.float32))
                viewer.sync()
                if status!=last_status or now-last_print>=1:
                    counts=decoder.frames[0x59]; hz=counts/max(now-started,.001)
                    print(f'{status} | quat {hz:.1f}Hz age={age:.3f}s gyro_age={gyro_age:.3f}s '
                          f'bad_checksums={decoder.bad_checksum}',flush=True)
                    if body is not None:
                        _, rpy, gravity=attitude(body)
                        print('  BODY roll/pitch/yaw deg:',vector(rpy),'gravity:',vector(gravity))
                        if 'gyro' in values:
                            # Rotate sensor angular velocity into body frame.
                            g=np.radians(values['gyro']); u=mount[1:]
                            g=g+2*mount[0]*np.cross(u,g)+2*np.cross(u,np.cross(u,g))
                            print('  BODY gyro rad/s:',vector(g))
                    last_print=now; last_status=status
                time.sleep(max(0,1/60-(time.monotonic()-cycle)))
    finally:
        port.close()
        print('IMU port closed. No motor commands were sent.')


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped.')
