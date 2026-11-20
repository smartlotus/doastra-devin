import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import n3_pipeline as n3


class N3SafetyTests(unittest.TestCase):
    def test_reconcile_charges_unaccounted_interval_once(self):
        s = {'used_seconds': 10., 'active_since': 100.}
        n3.reconcile_budget(s, 125.)
        self.assertEqual(s['used_seconds'], 35.)
        n3.reconcile_budget(s, 200.)
        self.assertEqual(s['used_seconds'], 35.)

    def test_child_liveness_includes_creation_time(self):
        import psutil
        created = psutil.Process().create_time()
        self.assertTrue(n3.child_alive({'child': {'pid': os.getpid(), 'created': created}}))
        self.assertFalse(n3.child_alive({'child': {'pid': os.getpid(), 'created': created-100}}))

    def test_resume_refuses_live_child_before_budget_or_stop_mutation(self):
        c = n3.read_json(n3.CONFIG)
        identity = {'config': c, 'plan': []}
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as tmp:
            run = Path(tmp)
            n3.write_json(run/'manifest.json', identity)
            state = {'used_seconds': 12., 'active_since': 100., 'child': {'pid': 123, 'created': 1}}
            n3.write_json(run/'state.json', state)
            with patch('spatial.runtime.check_runtime'), patch('spatial.runtime.ProjectLock'), \
                 patch.object(n3, 'input_identity', return_value=identity), \
                 patch.object(n3, 'child_alive', return_value=True) as live, \
                 patch.object(n3, 'reconcile_budget') as budget:
                with self.assertRaisesRegex(RuntimeError, 'still alive'):
                    n3.execute(run, c, rehearsal=True)
                live.assert_called_once_with(state)
                budget.assert_not_called()
            self.assertEqual(n3.read_json(run/'state.json'), state)

    def test_exhausted_resume_does_not_reset_budget(self):
        c = n3.read_json(n3.CONFIG)
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as tmp:
            run = Path(tmp)
            identity = {'config': c, 'plan': []}
            n3.write_json(run/'manifest.json', identity)
            n3.write_json(run/'state.json', {'used_seconds': 28800., 'active_since': None})
            with patch('spatial.runtime.check_runtime'), patch('spatial.runtime.ProjectLock'), \
                 patch.object(n3, 'input_identity', return_value=identity):
                with self.assertRaisesRegex(RuntimeError, 'budget exhausted'):
                    n3.execute(run, c, rehearsal=True)
            self.assertEqual(n3.read_json(run/'state.json')['used_seconds'], 28800.)

    def test_frozen_identity_drift_rejected(self):
        c = n3.read_json(n3.CONFIG)
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as tmp:
            run = Path(tmp); n3.write_json(run/'manifest.json', {'old': True})
            with patch('spatial.runtime.check_runtime'), patch('spatial.runtime.ProjectLock'), \
                 patch.object(n3, 'input_identity', return_value={'changed': True}):
                with self.assertRaisesRegex(ValueError, 'identity drift'):
                    n3.execute(run, c, rehearsal=True)

    def test_monitor_ready(self):
        import n3_monitor
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as tmp:
            text='\n'.join(n3_monitor.snapshot(Path(tmp)))
            self.assertIn('waiting for manual launch',text)
            self.assertIn('N4: disabled',text)


if __name__ == '__main__': unittest.main()
