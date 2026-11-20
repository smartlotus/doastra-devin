"""CPU closeout fixture: no provider or simulation calls."""
from pathlib import Path
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from extensions.can_r2 import prerequisite_deadline as deadline
from extensions.can_r2 import prerequisite_control as control


class PrerequisiteLifecycleTests(unittest.TestCase):
    def test_all_local_owners_resolve_the_same_project(self):
        expected = Path(__file__).resolve().parents[2]
        self.assertEqual(deadline.ROOT, expected)
        self.assertEqual(control.ROOT, expected)
        self.assertEqual(deadline.R, control.REPORT)

    def test_ready_closeout_controls_only_bound_cpu_and_records_inventory(self):
        with tempfile.TemporaryDirectory(dir=control.ROOT / '.runtime') as folder:
            report = Path(folder)
            binding = dict(owner_chat='01a15680-b37d-7193-9190-f5410765f9a7',
                           session=deadline.SESSION, endpoint='fixture-own-cpu',
                           allocation_epoch=0)
            (report / 'CPU_BINDING.json').write_text(json.dumps(binding))
            (report / 'RESOURCE_AUTHORIZATION.json').write_text(json.dumps(
                dict(account_balance_before_allocation=195.77)))
            (report / 'CPU_PREPARATION_CONTRACT.json').write_text(json.dumps(dict(
                resources_proposal=dict(release_trigger_after_allocation=3300,
                                        hard_release_after_allocation=3600))))
            (report / 'RELEASE_READY.json').write_text('{}')
            calls = []
            def fake_run(args, **kwargs):
                calls.append(args)
                return subprocess.CompletedProcess(args, 0, 'No active sessions\n', '')
            with patch.object(deadline, 'R', report), patch.object(
                    deadline.subprocess, 'run', side_effect=fake_run):
                deadline.main()
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][-3:], ['stop', '-s', deadline.SESSION])
            self.assertEqual(calls[1][-1], 'sessions')
            self.assertEqual(json.loads((report / 'RELEASE_COMMAND.json').read_text())[
                'endpoint'], 'fixture-own-cpu')
            self.assertTrue((report / 'POST_RELEASE_INVENTORY.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
