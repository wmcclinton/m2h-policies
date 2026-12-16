"""Bounded SocketCAN/serial I/O for the guarded launcher.
Only this process owns the sockets. SDO feedback is read before each new target
batch; host receipt times are not sensor acquisition timestamps.
"""
from collections import Counter
import fcntl
import math
import os
from pathlib import Path
import struct
import tempfile
import time
import numpy as np
from guard_core import GuardFault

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


class Hardware:
    IDLE=1
    POSITION=0x13

    def __init__(self, mapping, offsets, port, baud, writable=False):
        import serial
        import can
        self.can=can; self.mapping=mapping; self.offsets=np.array(offsets,dtype=float)
        self.writable=writable; self.buses={}; self.locks=[]; self.serial=None
        self.decoder=Decoder(); self.values={}; self.times={}; self.closed=False
        try:
            for channel in ('can0','can1'):
                lock=Path(tempfile.gettempdir())/f'bhl_guard_{os.getuid()}_{channel}.lock'
                f=lock.open('a'); self.locks.append(f)
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                ids=[row[1] for row in mapping if row[0]==channel]
                self.buses[channel]=can.Bus(interface='socketcan',channel=channel,
                    receive_own_messages=False,
                    can_filters=[dict(can_id=(11<<7)|i,can_mask=0x7ff,extended=False) for i in ids])
            self.serial=serial.Serial(port=None,baudrate=baud,timeout=0,exclusive=True)
            self.serial.dtr=False; self.serial.rts=False; self.serial.port=port
            self.serial.open()
        except BaseException:
            self.close()
            raise

    def poll_imu(self):
        n=self.serial.in_waiting
        # Large queues may contain old packets: do not mark them fresh on decoding.
        if n>1024:
            raise GuardFault(f'IMU input backlog ({n} bytes); refusing delayed data')
        data=self.serial.read(n)
        now=time.monotonic()
        for name,value in self.decoder.feed(data):
            self.values[name]=value; self.times[name]=now
        return now

    def imu_sample(self):
        self.poll_imu()
        if 'quat' not in self.values or 'gyro' not in self.values:
            raise GuardFault('IMU quaternion/gyro not yet received')
        return (self.values['quat'].copy(), self.values['gyro'].copy(),
                self.times['quat'],self.times['gyro'])

    def send(self, channel, function, motor, data=b''):
        if not self.writable and function != 12:
            raise GuardFault('Actuator write attempted in read-only mode')
        if not self.writable and (len(data)!=3 or data[0]!=0x40):
            raise GuardFault('Only SDO reads are allowed in read-only mode')
        self.buses[channel].send(self.can.Message(arbitration_id=(function<<7)|motor,
            is_extended_id=False,data=data),timeout=.005)

    def read(self, channel, motor, register, fmt='f', timeout=.01):
        bus=self.buses[channel]
        deadline=time.monotonic()+timeout
        # The stock SDO response has no register index; serialize requests and
        # drain old frames first. Other CAN applications MUST be stopped.
        while bus.recv(timeout=0) is not None:
            if time.monotonic()>deadline: raise GuardFault(f'{channel}: continuous competing CAN traffic')
        self.send(channel,12,motor,struct.pack('<BH',0x40,register))
        while time.monotonic()<deadline:
            self.poll_imu()
            msg=bus.recv(timeout=min(.001,max(0,deadline-time.monotonic())))
            if msg is None: continue
            if msg.is_error_frame: raise GuardFault(f'{channel}: CAN error frame')
            if (msg.arbitration_id==(11<<7)|motor and not msg.is_extended_id
                    and not msg.is_remote_frame and len(msg.data)==4):
                value=struct.unpack('<'+fmt,msg.data)[0]
                if not math.isfinite(value): raise GuardFault(f'{channel}:{motor} nonfinite register {register:#x}')
                return value,time.monotonic()
        raise GuardFault(f'{channel}:{motor} missing feedback register={register:#x}')

    def write_float(self, channel, motor, register, value):
        if not self.writable: raise GuardFault('Writes disabled')
        self.send(channel,12,motor,struct.pack('<BHBf',0x20,register,0,float(value)))
        actual,_=self.read(channel,motor,register)
        if not math.isclose(actual,value,rel_tol=1e-5,abs_tol=1e-6):
            raise GuardFault(f'Parameter readback mismatch {channel}:{motor} register={register:#x}')

    def mode(self, channel, motor, mode):
        self.send(channel,0,motor,struct.pack('<BB',mode,motor))

    def status(self, index, expected_mode=None):
        channel,motor,_,_,name=self.mapping[index]
        mode,_=self.read(channel,motor,0x010,'I')
        error,_=self.read(channel,motor,0x014,'I')
        if expected_mode is not None and mode!=expected_mode:
            raise GuardFault(f'{name}: mode {mode:#x}, expected {expected_mode:#x}')
        if error: raise GuardFault(f'{name}: firmware error bits={error:#x}')
        return mode

    def sample(self):
        pos=np.zeros(12);vel=np.zeros(12);pt=np.zeros(12);vt=np.zeros(12)
        for channel,motor,sign,index,_ in self.mapping:
            raw,pt[index]=self.read(channel,motor,0x060)
            speed,vt[index]=self.read(channel,motor,0x054)
            pos[index]=sign*raw-self.offsets[index]
            vel[index]=sign*speed
        return pos,vel,pt,vt

    def prepare(self):
        """IDLE and configure gains; no positioning or firmware flash writes."""
        if not self.writable: raise GuardFault('Cannot prepare in read-only mode')
        failures=self.idle_all()
        if failures: raise GuardFault('Could not idle motors: '+'; '.join(failures))
        versions=[]
        for i,(channel,motor,_,_,name) in enumerate(self.mapping):
            self.status(i,self.IDLE)
            firmware,_=self.read(channel,motor,0x004,'I')
            watchdog,_=self.read(channel,motor,0x008,'I')
            versions.append(dict(joint=name,firmware=hex(firmware),reported_watchdog_ms=watchdog))
            if watchdog==0 or watchdog>1000:
                raise GuardFault(f'{name}: reported firmware watchdog {watchdog} ms is disabled or above 1000 ms')
            # Match the previously used hardware gains/torque limit. This is NOT a supply-current limit.
            for register,value in [(0x020,20.0),(0x024,0.0),(0x028,2.0),(0x02c,0.0),(0x030,4.0)]:
                self.write_float(channel,motor,register,value)
        # No watchdog register writes: runtime readback does not prove timer reconfiguration.
        return versions

    def enable_position(self, measured, check):
        # Set each target to the fresh measured angle BEFORE entering position mode.
        for channel,motor,sign,index,_ in self.mapping:
            check()
            raw=(measured[index]+self.offsets[index])*sign
            self.send(channel,6,motor,struct.pack('<ff',raw,0.0))
        for i,(channel,motor,_,_,_) in enumerate(self.mapping):
            check()
            self.send(channel,14,motor)
            self.mode(channel,motor,self.POSITION)
            self.status(i,self.POSITION)

    def targets(self, targets, check):
        targets=np.asarray(targets,dtype=float)
        if targets.shape!=(12,) or not np.isfinite(targets).all():
            raise GuardFault('Nonfinite/wrong-shape outgoing targets')
        # Check the latest IMU age and total cycle deadline between individual sends.
        for channel,motor,sign,index,_ in self.mapping:
            check()
            raw=(targets[index]+self.offsets[index])*sign
            self.send(channel,6,motor,struct.pack('<ff',raw,0.0))

    def idle_all(self):
        failures=[]
        for channel,motor,_,_,name in self.mapping:
            if channel not in self.buses: continue
            try: self.mode(channel,motor,self.IDLE)
            except Exception as exc: failures.append(f'{name}: {exc}')
        return failures

    def close(self):
        if self.closed: return
        self.closed=True
        errors=[]
        if self.writable: errors.extend(self.idle_all())
        # Stop trying position targets regardless of any failed IDLE sends.
        if self.serial is not None:
            try: self.serial.close()
            except Exception as e: errors.append(f'serial close: {e}')
        for name,bus in self.buses.items():
            try: bus.shutdown()
            except Exception as e: errors.append(f'{name} close: {e}')
        for f in self.locks:
            try: f.close()
            except Exception as e: errors.append(f'lock close: {e}')
        if errors: print('SHUTDOWN ERRORS: '+'; '.join(errors)+'; use the hardware power cutoff.',flush=True)
        elif self.writable: print('IDLE commands sent; delivery is not independently confirmed. Connections closed.',flush=True)
        else: print('Read-only connections closed; no actuator writes sent.',flush=True)
