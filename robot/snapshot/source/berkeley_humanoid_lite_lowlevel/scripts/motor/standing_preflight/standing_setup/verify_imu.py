#!/usr/bin/env python3
"""Read-only IM10A/WIT serial IMU diagnostic. Does not import Humanoid or open CAN.

Run with other IMU readers and motor-control programs stopped:
  python verify_imu.py --port /dev/ttyUSB0 --baud 460800 --seconds 20
  python verify_imu.py --list-ports

Keep the supported robot stationary for the first run. For a second run,
slowly tilt the torso forward/back, then left/right, then turn it about vertical.
Record which sensor axes respond; do not assume the sensor is aligned to the
robot. This utility applies NO mounting rotation, bias subtraction, calibration,
or IMU configuration writes. It never writes serial command bytes.

Frames/scales: WIT standard serial protocol, as used by the supplied imu.py.
https://wit-motion.gitbook.io/witmotion-sdk/wit-standard-protocol/wit-standard-communication-protocol
Acceleration is specific force in g; multiply by 9.80665 for m/s^2.
Gyro is deg/s and also displayed in rad/s. Quaternion is interpreted as wxyz.
Derived attitude assumes a sensor-to-world quaternion and must be verified by
the physical tilt tests; a valid checksum alone cannot confirm frame conventions.
Host receive ages/rates are NOT device timestamps or end-to-end latency.
Statistics include all received samples: gyro mean estimates bias ONLY at rest.
No output from this tool certifies that a standing policy is ready to enable.
Dependencies: numpy, pyserial. No motor drivers or policy packages are required.
"""
import argparse
from collections import Counter, defaultdict
import math
import struct
import time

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


def run(args):
    import serial
    decoder = Decoder()
    samples = defaultdict(list)
    latest, times = {}, {}
    counts, previous_counts = Counter(), Counter()
    maximum_gap = defaultdict(float)
    port = serial.Serial(port=None, baudrate=args.baud, timeout=.1, exclusive=True)
    # Avoid intentionally asserting modem-control lines. Some USB bridges may
    # still toggle them at open; no serial configuration commands are sent.
    port.dtr = False
    port.rts = False
    port.port = args.port
    started = last_print = time.monotonic()
    print(f'Reading {args.port} at {args.baud} baud for {args.seconds:g}s.')
    print('SENSOR-frame values. No CAN, no motor commands, no IMU configuration writes.')
    print('Keep still for bias/noise statistics; use a separate run for tilt tests.')
    try:
        port.open()
        started = last_print = time.monotonic()
        while time.monotonic() - started < args.seconds:
            chunk = port.read(min(max(1, port.in_waiting), 4096))
            now = time.monotonic()
            for name, value in decoder.feed(chunk):
                if name in times:
                    maximum_gap[name] = max(maximum_gap[name], now-times[name])
                times[name] = now
                latest[name] = value
                counts[name] += 1
                samples[name].append(value)
            if now - last_print >= 1.0:
                window = now-last_print
                print(f'\nElapsed {now-started:.1f}s | bad checksums={decoder.bad_checksum} '
                      f'| discarded bytes={decoder.discarded}', flush=True)
                for name in ('accel', 'gyro', 'euler', 'quat'):
                    if name not in latest:
                        print(f'  {name:5s}: NO PACKETS')
                        continue
                    age = now-times[name]
                    rate = (counts[name]-previous_counts[name])/window
                    status = 'STALE' if age > args.stale else 'fresh'
                    units = {'accel':'g', 'gyro':'deg/s', 'euler':'deg (roll,pitch,yaw)',
                             'quat':'(w,x,y,z)'}[name]
                    print(f'  {name:5s}: {vector(latest[name])} {units} '
                          f'| {rate:.1f}Hz | age={age:.3f}s {status}')
                if 'gyro' in latest:
                    print(f"  gyro rad/s: {vector(np.radians(latest['gyro']))}")
                if 'accel' in latest:
                    print(f"  |accel|={np.linalg.norm(latest['accel']):.4f}g")
                if 'quat' in latest:
                    norm, rpy, gravity = attitude(latest['quat'])
                    print(f'  |q|={norm:.6f}')
                    if rpy is None:
                        print('  INVALID quaternion norm; derived attitude suppressed.')
                    else:
                        print(f'  q-derived roll/pitch/yaw={vector(rpy)} deg')
                        print(f'  projected gravity SENSOR frame={vector(gravity)}')
                previous_counts = counts.copy()
                last_print = now
    except KeyboardInterrupt:
        print('\nInterrupted.')
    finally:
        port.close()
        elapsed = max(time.monotonic()-started, 1e-9)
        print('\n--- IMU SUMMARY ---')
        print(f'Elapsed={elapsed:.2f}s | bad checksums={decoder.bad_checksum} '
              f'| discarded bytes={decoder.discarded}')
        print('Valid frame counts:', {f'0x{k:02X}':v for k,v in decoder.frames.items()})
        for name in ('accel', 'gyro', 'euler', 'quat'):
            if not samples[name]:
                print(f'{name}: NO VALID PACKETS')
                continue
            values = np.array(samples[name])
            age = time.monotonic()-times[name]
            print(f'{name}: n={len(values)}, average={len(values)/elapsed:.1f}Hz, '
                  f'last age={age:.3f}s, max observed gap={maximum_gap[name]:.3f}s')
            if name == 'gyro':
                print('gyro mean deg/s:', vector(values.mean(axis=0)))
                print('gyro std  deg/s:', vector(values.std(axis=0)))
                print('gyro mean rad/s:', vector(np.radians(values.mean(axis=0))))
            elif name in ('accel', 'quat'):
                norms = np.linalg.norm(values,axis=1)
                print(f'{name} norm min/mean/max: {norms.min():.6f} / '
                      f'{norms.mean():.6f} / {norms.max():.6f}')
        missing = [name for name in ('gyro','quat') if name not in times]
        stale = [name for name in ('gyro','quat') if name in times and
                 time.monotonic()-times[name] > args.stale]
        if missing or stale:
            print(f'Policy-required streams: MISSING={missing}, STALE={stale}')
        else:
            print('Gyro and quaternion packets received; mounting/signs and policy suitability remain unverified.')
        print('Summary is diagnostic only. Do not enable motors based on packet presence alone.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', default='/dev/ttyUSB0')
    parser.add_argument('--baud', type=int, default=9600)
    parser.add_argument('--seconds', type=float, default=20.)
    parser.add_argument('--stale', type=float, default=.2,
                        help='Diagnostic freshness threshold, seconds; not a validated policy limit.')
    parser.add_argument('--list-ports', action='store_true')
    args = parser.parse_args()
    if args.seconds <= 0 or args.stale <= 0 or args.baud <= 0:
        parser.error('seconds, stale and baud must be positive')
    try:
        if args.list_ports:
            from serial.tools import list_ports
            for p in list_ports.comports():
                print(p.device, p.description, p.hwid)
            return
        run(args)
    except Exception as error:
        parser.exit(1, f'ERROR: {error}\n')


if __name__ == '__main__':
    main()
