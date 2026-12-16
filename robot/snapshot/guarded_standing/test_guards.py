"""Hardware-free regression and fault-injection tests. python -m unittest -v test_guards"""
import contextlib
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import time
import types
import unittest
import numpy as np
import yaml
from guard_core import TargetGuard, Limits, GuardFault, body_imu
from guard_config import NAMES, confirmed_calibration
from guard_io import Hardware, Decoder
from guard_keyboard import Keyboard
from run_standing_guarded import Policy

INITIAL=np.array([0,0,-.2,.4,-.3,0]*2)
LOW=np.array([-.8,-.8,-1.8,-.1,-.8,-.4]*2)
HIGH=np.array([.8,.8,1.,2.4,.8,.4]*2)


def guard(): return TargetGuard(INITIAL,LOW,HIGH,NAMES)


def ready_guard():
    g=guard();g.begin_initial(INITIAL,10)
    g.next_target(10.02,INITIAL)
    g.update_ready(INITIAL,np.zeros(12),10.02)
    g.update_ready(INITIAL,np.zeros(12),11.03)
    g.last_time=11.03
    return g


class TargetTests(unittest.TestCase):
    def test_initial_target_does_not_jump(self):
        g=guard();start=INITIAL+.1;g.begin_initial(start,10)
        out=g.next_target(10.02,start)
        self.assertLessEqual(np.max(abs(out-start)),math.radians(10)*.02+1e-12)

    def test_initial_ramp_reaches_and_holds(self):
        g=guard();p=INITIAL+.3;g.begin_initial(p,10)
        for step in range(1,351): p=g.next_target(10+step*.02,p)
        self.assertEqual(g.state,'HOLD');np.testing.assert_allclose(p,INITIAL,atol=1e-8)

    def test_r_requires_reached_pose_and_dwell(self):
        g=guard();g.begin_initial(INITIAL,10);g.next_target(10.02,INITIAL)
        self.assertFalse(g.begin_policy(10.03))
        g.update_ready(INITIAL,np.zeros(12),10.04)
        self.assertFalse(g.begin_policy(10.5))
        g.update_ready(INITIAL,np.zeros(12),11.1)
        self.assertTrue(g.begin_policy(11.1))

    def test_readiness_resets_when_joint_moves(self):
        g=ready_guard();self.assertTrue(g.ready)
        g.update_ready(INITIAL,np.ones(12),11.04);self.assertFalse(g.ready)

    def test_readiness_rejects_pose_error(self):
        g=ready_guard();g.update_ready(INITIAL+.2,np.zeros(12),11.04)
        self.assertFalse(g.begin_policy(11.04))

    def test_policy_blend_and_speed_bound(self):
        g=ready_guard();self.assertTrue(g.begin_policy(11.03));p=INITIAL.copy()
        raw=INITIAL.copy();raw[3]+=math.radians(43)
        last=p.copy()
        for step in range(1,351):
            p=g.next_target(11.03+step*.02,p,raw)
            self.assertLessEqual(np.max(abs(p-last)),math.radians(20)*.02+1e-10)
            self.assertTrue(np.all(p>=LOW) and np.all(p<=HIGH));last=p.copy()
        np.testing.assert_allclose(p,raw,atol=1e-8);self.assertEqual(g.state,'POLICY')

    def test_late_cycle_never_increases_step_budget(self):
        g=ready_guard();g.begin_policy(11.03);g.started=6
        p=INITIAL.copy();raw=p.copy();raw[3]+=.6
        out=g.next_target(11.09,p,raw)
        self.assertLessEqual(np.max(abs(out-p)),math.radians(20)*.02+1e-12)

    def test_stalled_motor_aborts_not_continued_target_growth(self):
        g=ready_guard();g.begin_policy(11.03);raw=INITIAL.copy();raw[3]+=.7
        with self.assertRaisesRegex(GuardFault,'Target/feedback'):
            for step in range(1,600): g.next_target(11.03+step*.02,INITIAL,raw)
        self.assertEqual(g.state,'FAULT')

    def test_bounds_rejected_before_blending(self):
        g=ready_guard();g.begin_policy(11.03);raw=INITIAL.copy();raw[5]=1
        with self.assertRaisesRegex(GuardFault,'outside model bounds'):g.next_target(11.05,INITIAL,raw)

    def test_gross_proposal_jump_rejected(self):
        g=ready_guard();g.begin_policy(11.03);raw=INITIAL.copy();raw[3]+=1.2
        with self.assertRaisesRegex(GuardFault,'proposal jump'):g.next_target(11.05,INITIAL,raw)

    def test_nan_proposal_rejected(self):
        g=ready_guard();g.begin_policy(11.03)
        with self.assertRaises(GuardFault):g.next_target(11.05,INITIAL,np.full(12,np.nan))

    def test_loop_stall_latches_fault(self):
        g=ready_guard()
        with self.assertRaisesRegex(GuardFault,'loop gap'):g.next_target(12,INITIAL)
        with self.assertRaises(GuardFault):g.next_target(12.02,INITIAL)

    def check(self,g,pt=None,vt=None,qt=9.99,gt=9.99,q=None):
        return g.check_feedback(10,INITIAL,np.zeros(12),np.full(12,9.99) if pt is None else pt,
            np.full(12,9.99) if vt is None else vt,np.array([1.,0,0,0]) if q is None else q,np.zeros(3),qt,gt)

    def test_fresh_feedback_accepted(self):self.check(guard())
    def test_missing_joint_not_reused(self):
        pt=np.full(12,9.99);pt[8]=0
        with self.assertRaisesRegex(GuardFault,'stale'):self.check(guard(),pt=pt)
    def test_stale_velocity_rejected(self):
        vt=np.full(12,9.99);vt[2]=9.8
        with self.assertRaises(GuardFault):self.check(guard(),vt=vt)
    def test_stale_quaternion_rejected(self):
        with self.assertRaises(GuardFault):self.check(guard(),qt=9.8)
    def test_stale_gyro_rejected_even_when_quaternion_fresh(self):
        with self.assertRaises(GuardFault):self.check(guard(),gt=9.8)
    def test_future_stamp_rejected(self):
        with self.assertRaises(GuardFault):self.check(guard(),qt=11)
    def test_excessive_tilt_rejected(self):
        with self.assertRaisesRegex(GuardFault,'tilt'):self.check(guard(),q=np.array([math.cos(.5),math.sin(.5),0,0]))
    def test_degrees_to_radians_once(self):
        q,g=body_imu([1,0,0,0],[180,0,0],[1,0,0,0]);np.testing.assert_allclose(g,[math.pi,0,0])


class IOTests(unittest.TestCase):
    def test_crc_and_fragmentation(self):
        d=Decoder();head=b'\x55\x52'+struct.pack('<hhhh',1,2,3,0);frame=head+bytes([sum(head)&255])
        self.assertEqual(d.feed(frame[:3]),[]);self.assertEqual(d.feed(frame[3:])[0][0],'gyro')
        bad=bytearray(frame);bad[-1]^=1;self.assertEqual(d.feed(bad),[]);self.assertEqual(d.bad_checksum,1)

    def test_backlog_rejected(self):
        hw=Hardware.__new__(Hardware);hw.serial=types.SimpleNamespace(in_waiting=1025)
        with self.assertRaisesRegex(GuardFault,'backlog'):hw.poll_imu()

    def test_shutdown_continues_after_failed_motor_idle(self):
        hw=Hardware.__new__(Hardware);hw.closed=False;hw.writable=True;hw.serial=None;hw.locks=[]
        calls=[];hw.mapping=[('can0',i,1,i,str(i)) for i in range(12)]
        hw.buses={'can0':types.SimpleNamespace(shutdown=lambda:calls.append('closed'))}
        def mode(c,i,m):
            calls.append(i)
            if i==3:raise OSError('injected bus failure')
        hw.mode=mode
        with contextlib.redirect_stdout(io.StringIO()):hw.close()
        self.assertEqual(calls,list(range(12))+['closed'])
        hw.close();self.assertEqual(len(calls),13)

    def test_readonly_rejects_mode_and_parameter_writes(self):
        hw=Hardware.__new__(Hardware);hw.writable=False
        with self.assertRaises(GuardFault):hw.send('can0',0,1,b'\x01\x01')
        with self.assertRaises(GuardFault):hw.send('can0',12,1,b'\x20xxxxxxx')

    def test_stop_wins_and_arrows_ignored(self):
        k=Keyboard();self.assertEqual(k.decode(b'\x1b['),'');self.assertEqual(k.decode(b'A'),'')
        self.assertEqual(k.decode(b'irq'),'irq')  # launcher tests q before i/r

    def test_targets_stop_batch_when_check_fails(self):
        hw=Hardware.__new__(Hardware);hw.offsets=np.arange(12)*.01
        hw.mapping=[('can0',i,-1,i,str(i)) for i in range(12)];sent=[];hw.send=lambda *a:sent.append(a)
        def check():
            if len(sent)==3:raise GuardFault('stale gyro mid-batch')
        with self.assertRaises(GuardFault):hw.targets(np.ones(12),check)
        self.assertEqual(len(sent),3)
        self.assertAlmostEqual(struct.unpack('<ff',sent[1][-1])[0],-1.01,places=6)

    def test_missing_sdo_has_bounded_timeout(self):
        hw=Hardware.__new__(Hardware);hw.buses={'can0':types.SimpleNamespace(recv=lambda timeout:None)}
        hw.send=lambda *a:None;hw.poll_imu=lambda:None
        started=time.monotonic()
        with self.assertRaisesRegex(GuardFault,'missing feedback'):hw.read('can0',1,0x060,timeout=.002)
        self.assertLess(time.monotonic()-started,.1)

    def test_sdo_rejects_nonfinite_feedback(self):
        replies=[None,types.SimpleNamespace(arbitration_id=(11<<7)|1,is_error_frame=False,
                    is_extended_id=False,is_remote_frame=False,data=struct.pack('<f',float('nan')))]
        hw=Hardware.__new__(Hardware);hw.buses={'can0':types.SimpleNamespace(recv=lambda timeout:replies.pop(0))}
        hw.send=lambda *a:None;hw.poll_imu=lambda:None
        with self.assertRaisesRegex(GuardFault,'nonfinite'):hw.read('can0',1,0x060)


class PolicyTests(unittest.TestCase):
    def test_observation_order_and_effective_previous_action(self):
        p=Policy.__new__(Policy);p.default=INITIAL;p.scale=.25;p.lower=np.full(12,-10000);p.upper=np.full(12,10000);p.key='obs'
        captured=[]
        p.session=types.SimpleNamespace(run=lambda _,feed:(captured.append(feed['obs'].copy()) or [np.ones((1,12))]))
        previous=np.arange(12)*.01
        target,obs=p.propose(np.array([1.,0,0,0]),np.array([.1,.2,.3]),INITIAL+.02,np.ones(12)*.03,previous)
        np.testing.assert_allclose(obs[:3],0);np.testing.assert_allclose(obs[3:6],[.1,.2,.3])
        np.testing.assert_allclose(obs[6:9],[0,0,-1]);np.testing.assert_allclose(obs[9:21],.02)
        np.testing.assert_allclose(obs[21:33],.03);np.testing.assert_allclose(obs[33:],previous)
        np.testing.assert_allclose(target,INITIAL+.25);np.testing.assert_allclose(p.effective_action(INITIAL+.05),.2)



class LauncherTests(unittest.TestCase):
    def run_fake(self, mode, fail_after=None):
        from unittest.mock import patch
        import run_standing_guarded as app
        import guard_io
        clock=types.SimpleNamespace(now=10.)
        hardware=[]
        class FakePolicy:
            def __init__(self,cfg,repo):self.default=INITIAL.copy();self.path=repo/'test.onnx';self.scale=.25
            def propose(self,q,g,p,v,prev):
                target=INITIAL.copy();target[3]+=.2
                return target,np.r_[np.zeros(3),g,[0,0,-1],p-INITIAL,v,prev]
            def effective_action(self,t):return (t-INITIAL)/.25
        class FakeHardware:
            IDLE=1;POSITION=19
            def __init__(self,*a,**kw):
                self.writable=kw['writable'];self.values={'quat':1,'gyro':1};self.decoder=types.SimpleNamespace(bad_checksum=0)
                self.positions=INITIAL.copy();self.closed=False;self.enabled=False;self.samples=0;self.writes=[]
                hardware.append(self)
            def prepare(self):return []
            def poll_imu(self):pass
            def sample(self):
                self.samples+=1;clock.now+=.001
                if fail_after and self.samples==fail_after:raise GuardFault('injected feedback loss')
                return self.positions.copy(),np.zeros(12),np.full(12,clock.now),np.full(12,clock.now)
            def imu_sample(self):return np.array([1.,0,0,0]),np.zeros(3),clock.now,clock.now
            def status(self,*a):return 19 if self.enabled else 1
            def enable_position(self,p,check):check();self.enabled=True
            def targets(self,t,check):
                assert self.writable
                check();self.writes.append(t.copy());self.positions=t.copy()
            def close(self):self.closed=True;self.enabled=False
        class FakeKeys:
            def __init__(self):self.initial=False;self.policy=False
            def poll(self):
                if not self.initial:self.initial=True;return 'i'
                if clock.now>12 and not self.policy:self.policy=True;return 'r'
                return ''
        def sleep(t):clock.now+=max(t,0)
        cfg=dict(policy_dt=.02,joint_kp=20,joint_kd=2)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp);(root/'test.onnx').write_bytes(b'test')
            (root/'config.yaml').write_text(yaml.safe_dump(cfg));(root/'cal.yaml').write_text('fixture');(root/'model.xml').write_text('fixture')
            argv=['run','--repo',str(root),'--config','config.yaml','--calibration','cal.yaml','--xml','model.xml','--seconds','5','--policy-seconds','1']
            if mode:argv.append(mode)
            with patch.object(app,'Policy',FakePolicy),patch.object(app,'model_bounds',return_value=(LOW,HIGH)),patch.object(app,'confirmed_calibration',return_value=(np.zeros(12),[])),patch.object(guard_io,'Hardware',FakeHardware),patch.object(app,'Keyboard',FakeKeys),patch.object(app.time,'monotonic',side_effect=lambda:clock.now),patch.object(app.time,'sleep',side_effect=sleep),patch.object(app.sys,'argv',argv),patch.object(app.sys.stdin,'isatty',return_value=True),patch.object(app.termios,'tcgetattr',return_value=[]),patch.object(app.termios,'tcsetattr'),patch.object(app.tty,'setcbreak'),patch.object(app.signal,'signal'),contextlib.redirect_stdout(io.StringIO()):
                if fail_after:
                    with self.assertRaisesRegex(GuardFault,'injected feedback'):app.main()
                else:app.main()
            logs=list(root.glob('guarded_standing_logs/*/trace.jsonl'))
            records=[] if not logs else [json.loads(line) for line in logs[0].read_text().splitlines()]
        return hardware,records

    def test_offline_mode_never_constructs_hardware(self):
        hardware,records=self.run_fake(None);self.assertEqual(hardware,[])

    def test_readonly_mode_never_writes_targets(self):
        hardware,records=self.run_fake('--read-only');self.assertTrue(hardware[0].closed)
        self.assertEqual(hardware[0].writes,[]);self.assertTrue(all(r['sent'] is None for r in records))

    def test_powered_path_transitions_and_stops_on_trial_timer(self):
        hardware,records=self.run_fake('--enable-motors')
        self.assertTrue(hardware[0].closed);self.assertFalse(hardware[0].enabled)
        self.assertIn('BLENDING',{r['state'] for r in records})
        sent=np.array(hardware[0].writes)
        self.assertLessEqual(np.max(np.abs(np.diff(sent,axis=0))),math.radians(20)*.02+1e-8)

    def test_powered_path_feedback_fault_reaches_cleanup(self):
        hardware,records=self.run_fake('--enable-motors',fail_after=12)
        self.assertTrue(hardware[0].closed);self.assertFalse(hardware[0].enabled)

if __name__=='__main__':unittest.main()
