"""N9 control ordering, real progress contract and conservative recovery without GPU launch."""
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'tests')]
import n9_operations as ops
import n9_monitor as monitor
import n9_spatial_eval as n9
from spatial.core import write_json,read_json,file_hash
from spatial.control import process_identity


class RecoveryTests(unittest.TestCase):
    def test_live_or_unknown_identity_never_gets_cleared(self):
        for child in ({'pid':123},{'pid':123,'created':1}):
            with patch.object(n9,'process_alive',return_value=True):
                with self.assertRaises(n9.Blocked):n9.recover_dead_children(ROOT,{'children':[child]})

    def test_dead_children_charge_unaccounted_time_and_preserve_episode_bytes(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            run=Path(folder);path=run/'episodes/record.json';write_json(path,{'preserve':True})
            before=path.read_bytes();state={'children':[{'pid':123,'created':1}],
                                          'coordinator':{'pid':124,'created':2},'used_seconds':5.,'active_since':10.}
            with patch.object(n9,'process_alive',return_value=False),patch.object(n9.time,'time',return_value=30.):
                result=n9.recover_dead_children(run,state)
            self.assertEqual(result['used_seconds'],25.)
            self.assertEqual(result['children'],[]);self.assertIsNone(result['active_since'])
            self.assertEqual(path.read_bytes(),before);self.assertEqual(len(list(run.glob('recovery_*.json'))),1)

    def test_live_coordinator_prevents_dead_child_cleanup(self):
        state={'children':[{'pid':1,'created':1}],'coordinator':{'pid':2,'created':2}}
        with patch.object(n9,'process_alive',side_effect=lambda row:row['pid']==2):
            with self.assertRaisesRegex(n9.Blocked,'live coordinator'):n9.recover_dead_children(ROOT,state)


class OperatorTests(unittest.TestCase):
    def test_registered_run_uses_the_matrix_digest(self):
        self.assertEqual(ops.target_run().name,'n9_spatial_response_5703c375964a')

    def test_source_or_config_drift_refuses_dispatch_request(self):
        request={'command':'n9-chain','run':str(ops.target_run()),'config_hash':'wrong','recovery_config_hash':'wrong'}
        with self.assertRaisesRegex(RuntimeError,'configuration drift'):ops.check_request(request)

    def test_missing_report_is_not_completion(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            self.assertFalse(ops.report_complete(Path(folder)/'run',Path(folder)/'report'))

    def test_start_refuses_an_existing_active_control_request(self):
        from contextlib import nullcontext
        class Control:
            def __init__(self,root):pass
            def dispatch_lock(self):return nullcontext()
            def active(self):return True
        with patch.object(ops,'Controller',Control):
            with self.assertRaisesRegex(RuntimeError,'existing project worker'):ops.dispatch()

    def test_bad_operation_fails_without_spawning_a_child(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            operation=Path(folder)
            write_json(operation/'request.json',{'command':'wrong','run':str(ops.target_run()),'git_commit':'fixture'})
            with patch.object(ops.subprocess,'Popen') as spawn:
                with self.assertRaisesRegex(RuntimeError,'registered matrix'):ops.run_worker(operation)
            spawn.assert_not_called();self.assertEqual(read_json(operation/'status.json')['status'],'FAILED')

    def test_monitor_snapshot_does_not_create_operations(self):
        before=list((ROOT/'.runtime/control/operations').glob('*'))
        frame=monitor.snapshot();rendered=monitor.render(frame,25)
        self.assertIn('S1 short-term paper COMPLETE',rendered)
        self.assertIn('Q=close monitor',rendered)
        self.assertEqual(before,list((ROOT/'.runtime/control/operations').glob('*')))

    def test_manual_wrappers_use_the_shared_environment_entry(self):
        for name,action in [('发车N9.bat','Start'),('恢复N9.bat','Resume'),('暂停N9.bat','Pause'),('监控N9.bat','Monitor')]:
            self.assertIn('-Action '+action,(ROOT/name).read_text())
            self.assertIn('operations\\n9\\entry.ps1',(ROOT/name).read_text())
        self.assertIn('scripts/run.ps1',(ROOT/'operations/n9/entry.ps1').read_text())


class ChainGateTests(unittest.TestCase):
    def scenario(self,exit_codes):
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder,ExitStack() as stack:
            root=Path(folder);operation=root/'op';run=root/'runs/n9_fixture'
            config=copy.deepcopy(n9.load_config());config['rehearsal']['root']='.runtime/probe'
            config['acceptance_evidence']['recovery'].update(receipt='receipts/accepted.json',snapshot='receipts/paused.json')
            write_json(operation/'request.json',{'command':'n9-chain','run':str(run),'git_commit':'fixture',
                                                'resume':False,'recovery_only':False})
            stack.enter_context(patch.object(ops,'ROOT',root))
            stack.enter_context(patch.object(n9,'load_config',return_value=config))
            stack.enter_context(patch.object(ops,'check_request'))
            stack.enter_context(patch.object(ops,'check_gpu_idle'))
            calls=[];codes=iter(exit_codes)
            class Child:
                pid=99999999
                def __init__(self,argv,**kwargs):
                    calls.append(argv);self.returncode=next(codes)
                def poll(self):return self.returncode
            stack.enter_context(patch.object(ops.subprocess,'Popen',Child))
            with self.assertRaises(RuntimeError):ops.run_worker(operation)
            self.assertEqual(read_json(operation/'status.json')['status'],'FAILED')
            return calls

    def test_failed_rollout_cannot_capture_or_freeze(self):
        calls=self.scenario([1]);self.assertEqual(len(calls),1)
        self.assertIn('--rehearsal',calls[0]);self.assertNotIn('--freeze',calls[0])

    def test_failed_pause_capture_cannot_resume_or_enter_formal(self):
        calls=self.scenario([3,1]);self.assertEqual(len(calls),2)
        self.assertIn('--capture-paused',calls[1])
        self.assertFalse(any('--freeze' in args for args in calls))


class InterruptionTests(unittest.TestCase):
    """The 2026-09-22 formal N9 interruption, cell 2 halted at 78/100 with no traceback.

    Closing the launcher window killed supervisor, coordinator and rollout child together; the
    campaign budget kept draining over hours in which nothing ran; every entry point then refused
    without naming the one admissible action; and a single pause press would have refused the
    frozen matrix forever.
    """

    def detached_flags(self):
        return getattr(ops, 'DETACHED_FLAGS', 0)

    def test_the_supervisor_is_spawned_detached_from_the_launching_console(self):
        from contextlib import nullcontext
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as folder:
            run, operations = Path(folder) / 'run', Path(folder) / 'ops'
            operations.mkdir()
            write_json(run / 'state.json', {'children': [], 'active_since': None, 'used_seconds': 1.})
            class Control:
                def __init__(self, root): self.operations = operations
                def dispatch_lock(self): return nullcontext()
                def active(self): return False
            seen = {}
            class Silent:
                def __init__(self, argv, **kwargs):
                    seen.update(argv=argv, **kwargs)
                    self.returncode = 0
                def __enter__(self): return self
                def __exit__(self, *exc): return False
                @property
                def pid(self): return 99999999
            with patch.object(ops, 'Controller', Control), patch.object(ops, 'target_run', return_value=run), \
                    patch.object(ops, 'ensure_committed', return_value='fixture'), \
                    patch.object(ops.subprocess, 'Popen', Silent):
                ops.dispatch(True)
        self.assertEqual(seen.get('creationflags'), self.detached_flags(),
                         'the N9 supervisor must not die with the window that opened it')
        self.assertTrue(self.detached_flags() & subprocess.DETACHED_PROCESS,
                        'detached means no inherited console, not merely an invisible one')

    def test_every_phase_child_is_spawned_detached(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as folder:
            root, operation, run = Path(folder), Path(folder) / 'op', Path(folder) / 'runs/n9_fixture'
            config = copy.deepcopy(n9.load_config())
            config['rehearsal']['root'] = '.runtime/probe'
            config['acceptance_evidence']['recovery'].update(receipt='receipts/accepted.json',
                                                             snapshot='receipts/paused.json')
            write_json(operation / 'request.json', {'command': 'n9-chain', 'run': str(run),
                                                    'git_commit': 'fixture', 'resume': False,
                                                    'recovery_only': False})
            seen = {}
            class Child:
                pid = 99999999
                def __init__(self, argv, **kwargs):
                    seen.setdefault('calls', []).append((argv, kwargs))
                    self.returncode = 1
                def poll(self): return self.returncode
            with patch.object(ops, 'ROOT', root), patch.object(n9, 'load_config', return_value=config), \
                    patch.object(ops, 'check_request'), patch.object(ops, 'check_gpu_idle'), \
                    patch.object(ops.subprocess, 'Popen', Child):
                with self.assertRaises(RuntimeError): ops.run_worker(operation)
        flags = {kwargs.get('creationflags') for _argv, kwargs in seen['calls']}
        self.assertEqual(flags, {self.detached_flags()},
                         'a phase child attached to the operator console can be killed mid-rollout')

    def test_an_idle_interrupted_campaign_stops_draining_its_active_hours_budget(self):
        dead = {'used_seconds': 100., 'active_since': time.time() - 3600., 'children': [],
                'coordinator': {'pid': 424242, 'created': 1.0}}
        with patch.object(n9, 'process_alive', return_value=False):
            self.assertAlmostEqual(n9.budget_used(dead), 100., delta=1.)

    def test_a_live_coordinator_still_extrapolates_and_an_unattributed_one_is_conservative(self):
        live = {'used_seconds': 100., 'active_since': time.time() - 3600., 'children': [],
                'coordinator': {'pid': os.getpid(), 'created': 1.0}}
        with patch.object(n9, 'process_alive', return_value=True):
            self.assertGreater(n9.budget_used(live), 3000.)
        unattributed = {'used_seconds': 100., 'active_since': time.time() - 50., 'children': []}
        with patch.object(n9, 'process_alive', return_value=False):
            self.assertAlmostEqual(n9.budget_used(unattributed), 150., delta=2.)

    def test_recovery_records_the_stale_status_it_found(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as folder:
            run = Path(folder)
            write_json(run / 'heartbeat.json', {'status': 'RUNNING', 'cell': 'eval9_x'})
            write_json(run / 'eval9_x' / 'progress.json', {'episodes_committed': 78, 'batches': 100})
            state = {'children': [{'pid': 123, 'created': 1, 'cell': 'eval9_x'}],
                     'coordinator': {'pid': 124, 'created': 2}, 'used_seconds': 5.,
                     'active_since': 10.}
            with patch.object(n9, 'process_alive', return_value=False), \
                    patch.object(n9.time, 'time', return_value=30.):
                n9.recover_dead_children(run, state)
            ticket = read_json(next(run.glob('recovery_*.json')))
        self.assertEqual(ticket['found_status'], 'RUNNING')
        self.assertEqual(ticket['found_progress']['episodes_committed'], 78)
        self.assertIn('no terminal record', ticket['action'])

    def test_a_start_on_an_existing_run_names_the_run_and_the_resume_entry(self):
        from contextlib import nullcontext
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as folder:
            run, operations = Path(folder) / 'run', Path(folder) / 'ops'
            operations.mkdir()
            write_json(run / 'state.json', {'children': [], 'active_since': None, 'used_seconds': 1.})
            class Control:
                def __init__(self, root): self.operations = operations
                def dispatch_lock(self): return nullcontext()
                def active(self): return False
            with patch.object(ops, 'Controller', Control), patch.object(ops, 'target_run', return_value=run), \
                    patch.object(ops, 'ensure_committed', return_value='fixture'), \
                    patch.object(ops.subprocess, 'Popen') as spawn:
                with self.assertRaisesRegex(RuntimeError, 'state recorded') as caught:
                    ops.dispatch(False)
            spawn.assert_not_called()
            self.assertIn(str(run), str(caught.exception))
            self.assertIn('--resume', str(caught.exception))

    def test_pause_will_not_leave_a_stop_marker_that_refuses_the_frozen_matrix_forever(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as folder:
            root = Path(folder)
            probe = root / '.runtime/n9_intracell_recovery'
            probe.mkdir(parents=True)
            control = root / '.runtime/n9_intracell_control'
            config = copy.deepcopy(n9.load_config())
            config['rehearsal']['root'] = '.runtime/n9_intracell_recovery'
            with patch.object(ops, 'ROOT', root), patch.object(ops, 'RECOVERY_CONTROL', control), \
                    patch.object(ops, 'target_run', return_value=root / 'runs/n9_absent'), \
                    patch.object(n9, 'load_config', return_value=config):
                ops.pause()
                self.assertFalse((control / 'STOP').exists(),
                                 'a finished recovery probe must not collect a marker that '
                                 'verify_complete turns into a permanent launch refusal')
                self.assertTrue((root / 'STOP').is_file(), 'the formal pause itself still stands')
                write_json(probe / 'state.json', {
                    'children': [dict(process_identity(os.getpid()), cell='eval9_x')],
                    'active_since': time.time(), 'used_seconds': 1.})
                ops.pause()
                self.assertTrue((control / 'STOP').is_file(),
                                'a live recovery probe still has to honour the pause')

    def test_the_monitor_calls_a_dead_run_interrupted_and_points_at_resume(self):
        self.assertEqual(monitor.phase_of('FORMAL_EVALUATION', False), 'INTERRUPTED')
        self.assertEqual(monitor.phase_of('FORMAL_EVALUATION', True), 'FORMAL_EVALUATION')
        for terminal in ('COMPLETE', 'PAUSED', 'FAILED', 'NOT_STARTED'):
            self.assertEqual(monitor.phase_of(terminal, False), terminal)
        base = monitor.snapshot()
        frame = monitor.render(dict(base, phase='INTERRUPTED', supervisor_alive=False,
                                    child_alive=False, compute_alive=False), 25)
        self.assertIn('INTERRUPTED', frame)
        self.assertIn('resume', frame.lower())


if __name__=='__main__':unittest.main()
