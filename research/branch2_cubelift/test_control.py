"""CPU-only checks of B2 budget and operator boundaries; no native execution."""
from contextlib import ExitStack
import io
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from research.branch2_cubelift import control, engine
from research.branch2_cubelift.common import ROOT, read


class Controls(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='b2_controls_', dir=ROOT / '.runtime')
        self.run = Path(self.temp.name)
        self.stack = ExitStack()
        self.stack.enter_context(patch.object(control, 'RUN', self.run))
        self.stack.enter_context(patch.object(engine, 'RUN', self.run))

    def tearDown(self):
        self.stack.close()
        self.temp.cleanup()

    def test_budget_is_cumulative_and_failure_does_not_refund(self):
        c = {'caps': {'science': dict(controls=2, physics=100, renders=4, resets=0)}}
        with patch.object(engine, 'contract_cached', return_value=c):
            engine.reserve('science', controls=1, physics=50, renders=2)
            engine.reserve('science', controls=1, physics=50, renders=2)
            before = (self.run / 'BUDGET.json').read_bytes()
            with self.assertRaises(RuntimeError): engine.reserve('science', controls=1)
            self.assertEqual(before, (self.run / 'BUDGET.json').read_bytes())
            self.assertEqual(read(self.run / 'BUDGET.json')['reserved_upper_bounds']['science']['controls'], 2)

    def test_duplicate_dispatch_does_not_call_wmi(self):
        with patch.object(control, 'contract', return_value={'digest': 'x'}), \
             patch.object(control, 'stopped', return_value=False), \
             patch.object(control, 'status', return_value={'owner_alive': True}), \
             patch.object(control.subprocess, 'run') as spawn:
            with self.assertRaises(RuntimeError): control.dispatch('formal')
            spawn.assert_not_called()

    def test_missing_native_qualification_blocks_formal_dispatch(self):
        with patch.object(control, 'contract', return_value={'digest': 'x'}), \
             patch.object(control, 'stopped', return_value=False), \
             patch.object(control, 'status', return_value={'status': 'PREPARED'}), \
             patch.object(control.subprocess, 'run') as spawn:
            with self.assertRaises(FileNotFoundError): control.dispatch('formal')
            spawn.assert_not_called()
        self.assertFalse((self.run / 'FORMAL_ATTEMPT.json').exists())

    def test_pause_is_scoped_and_requires_real_owner(self):
        with patch.object(control, 'status', return_value={'owner_alive': False}):
            with self.assertRaises(RuntimeError): control.pause()
        self.assertFalse((self.run / 'STOP').exists())
        with patch.object(control, 'status', return_value={'owner_alive': True}):
            self.assertEqual(control.pause()['status'], 'PAUSE_REQUESTED_NOT_PAUSED')
        self.assertEqual(read(self.run / 'STOP')['scope'], 'B2_ONLY')

    def test_monitor_keys_and_extended_down_scan_never_control(self):
        keys = iter(['f', 'F', 'r', 'R', 'p', 'P', '\xe0', 'P', 'q'])
        with patch.object(control, 'status', return_value={'status': 'TEST_READ_ONLY'}), \
             patch('msvcrt.kbhit', return_value=True), patch('msvcrt.getwch', side_effect=lambda: next(keys)), \
             patch.object(control, 'pause') as pause, patch.object(control, 'resume') as resume, \
             patch.object(control, 'dispatch') as launch, patch('sys.stdout', new_callable=io.StringIO):
            control.monitor(False)
            pause.assert_not_called(); resume.assert_not_called(); launch.assert_not_called()
        self.assertEqual(list(self.run.iterdir()), [])

    def test_status_is_read_only(self):
        self.assertEqual(control.status()['status'], 'NOT_PREPARED')
        self.assertEqual(list(self.run.iterdir()), [])

    def test_resume_refuses_terminal_and_broader_stop(self):
        with patch.object(control, 'contract', return_value={'digest': 'x'}), \
             patch.object(control, 'status', return_value={'status': 'FAILED'}), \
             patch.object(control.subprocess, 'run') as spawn:
            with self.assertRaises(RuntimeError): control.resume()
            spawn.assert_not_called()
        from research.branch2_cubelift.common import write
        write(self.run / 'STOP', {'scope': 'B2_ONLY'})
        before = (self.run / 'STOP').read_bytes()
        with patch.object(control, 'contract', return_value={'digest': 'x'}), \
             patch.object(control, 'status', return_value={'status': 'PAUSED'}), \
             patch.object(control, 'ROOT', self.run), patch.object(control.subprocess, 'run') as spawn:
            with self.assertRaises(RuntimeError): control.resume()
            spawn.assert_not_called()
        self.assertEqual(before, (self.run / 'STOP').read_bytes())

    def test_completed_unit_is_verified_and_skipped_before_child_dispatch(self):
        from research.branch2_cubelift.common import write
        unit = {'run': 'runs/evaluation/b2_mock', 'root': 7, 'checkpoint_sha256': 'weights'}
        lab_run = self.run / unit['run']
        write(lab_run / 'EVALUATION_REPORT.json', {'complete': True})
        write(lab_run / 'manifest.json', {'seeds': [7], 'identity': {'checkpoint_sha256': 'weights',
              'b2_endpoint': {'contract_digest': 'contract'}, 'spec': {'task': 'cube_lift'}}})
        module = types.ModuleType('manipulation_lab.evaluation')
        module.eval_report = lambda _: {'complete': True, 'completed': 1}
        parent = types.ModuleType('manipulation_lab'); parent.__path__ = []
        with patch.object(engine, 'contract_cached', return_value={'units': [unit], 'digest': 'contract'}), \
             patch.object(engine, 'LAB', self.run), patch.object(engine, 'stopped', return_value=False), \
             patch.dict('sys.modules', {'manipulation_lab': parent, 'manipulation_lab.evaluation': module}), \
             patch.object(engine.subprocess, 'Popen') as spawn:
            self.assertTrue(engine.execute_registered_units({'pid': 1}))
            spawn.assert_not_called()

    def test_direct_worker_cannot_bypass_qualification_or_attempt(self):
        from research.branch2_cubelift.common import write
        c = {'digest': 'contract', 'native_engineering_review_accepted': True}
        with patch.object(control, 'contract', return_value=c), patch.object(control, 'stopped', return_value=False), \
             patch.object(control, 'admission') as admission:
            with self.assertRaises(FileNotFoundError): control.worker('formal')
            write(self.run / 'FORMAL_ATTEMPT.json', {'contract_digest': 'contract'})
            with self.assertRaises(RuntimeError): control.worker('formal')
            write(self.run / 'STATUS.json', {'status': 'QUALIFIED_PENDING_FORMAL'})
            with self.assertRaises(FileNotFoundError): control.worker('formal')
            write(self.run / 'NATIVE_QUALIFICATION.json', {'status': 'FAIL', 'contract_digest': 'contract'})
            with self.assertRaises(RuntimeError): control.worker('formal')
            admission.assert_not_called()
        self.assertFalse((self.run / 'owner.json').exists())


if __name__ == '__main__': unittest.main()
