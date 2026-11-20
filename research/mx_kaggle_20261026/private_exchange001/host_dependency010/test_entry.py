import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
from . import entry
from research.act_time_kaggle_20261026.revision005 import windows_store_bridge as bridge


class EntryTests(unittest.TestCase):
    def test_wrong_host_refuses_before_dependency_check(self):
        with patch.object(bridge, 'dependency_check') as dep:
            with self.assertRaises(ValueError):
                entry.check(__file__, sys.executable)
            dep.assert_not_called()

    def test_missing_google_refuses_before_sdk_or_observer(self):
        with patch.object(bridge, 'dependency_check', side_effect=ModuleNotFoundError('google.oauth2')):
            with patch.object(entry.subprocess, 'run') as child:
                with patch('research.mx_kaggle_20261026.private_exchange001.launch005.observer.run') as observer:
                    with self.assertRaises(ModuleNotFoundError):
                        entry.run('unused', 'unused', 'unused', host_python=sys.executable, sdk_python=sys.executable)
                    child.assert_not_called(); observer.assert_not_called()

    def test_sdk_failure_and_timeout_do_not_start_observer(self):
        with patch.object(bridge, 'dependency_check', return_value={}):
            for failure in (subprocess.CompletedProcess([], 1), subprocess.TimeoutExpired('probe', 30)):
                kwargs = {'side_effect': failure} if isinstance(failure, Exception) else {'return_value': failure}
                with patch.object(entry.subprocess, 'run', **kwargs):
                    with patch('research.mx_kaggle_20261026.private_exchange001.launch005.observer.run') as observer:
                        with self.assertRaises((RuntimeError, subprocess.TimeoutExpired)):
                            entry.run('unused', 'unused', 'unused', host_python=sys.executable, sdk_python=sys.executable)
                        observer.assert_not_called()

    def test_success_passes_original_arguments_without_budget(self):
        evidence = dict(sdk_python=str(Path(sys.executable).resolve()))
        with patch.object(entry, 'check', return_value=evidence) as check:
            with patch('research.mx_kaggle_20261026.private_exchange001.launch005.observer.run', return_value='original') as observer:
                self.assertEqual(entry.run('base', 'prepared', 'output', host_python='host', sdk_python='sdk'), 'original')
                check.assert_called_once_with('host', 'sdk')
                observer.assert_called_once_with('base', 'prepared', 'output', evidence['sdk_python'])

    def test_sdk_identity_mismatch_refuses(self):
        child = subprocess.CompletedProcess([], 0, json.dumps(dict(status='SDK_IMPORT_ONLY_PASS', executable=__file__)))
        with patch.object(bridge, 'dependency_check', return_value={}):
            with patch.object(entry.subprocess, 'run', return_value=child):
                with self.assertRaises(ValueError):entry.check(sys.executable, sys.executable)


if __name__ == '__main__':unittest.main()
