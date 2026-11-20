import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile
import unittest
from unittest.mock import patch
from . import notebook as n, runner, diagnostics


class IntegrationTests(unittest.TestCase):
    def test_full_runtime_overlay_and_binding(self):
        overlay=n.revision_overlay()
        prefix='research/act_eval_suffix_kaggle_20261026/prospective_mainline004_prefix_order/'
        with tempfile.TemporaryDirectory(dir=n.REPORT) as tmp:
            folder=Path(tmp)
            for name in ('runner.py','expanded_restore.py','adapter.py','read_retry.py','process_chain.py','REVISION.json'):
                (folder/name).write_bytes(overlay[prefix+name]['body'].encode())
            with patch.object(runner,'__file__',str(folder/'runner.py')):
                value=runner.binding(n.original.sha(folder/'REVISION.json'))
                self.assertEqual(set(value['sources']),{'runner.py','expanded_restore.py','adapter.py','read_retry.py','process_chain.py'})
                (folder/'adapter.py').write_text('tampered')
                with self.assertRaisesRegex(ValueError,'source differs'):
                    runner.binding(n.original.sha(folder/'REVISION.json'))
        runtime=overlay['research/act_eval_suffix_kaggle_20261026/prospective_mainline001/runtime.py']['body']
        compile(runtime,'remote-runtime','exec')
        self.assertIn('prospective_mainline004_prefix_order/runner.py',runtime)
        self.assertIn('contents_class(Contents,transport.TransportError,deadline)',runtime)
        self.assertIn("deadline=started+cfg['wall_seconds']",runtime)
        self.assertIn("end=started+cfg['wall_seconds']",runtime)

    def test_old_host_config_refused_before_claim_or_provider(self):
        config=n.ROOT/'reports/act_eval_suffix_kaggle_20261026/prospective_mainline003_diagnostics/prepared002/HOST_CONFIG.json'
        result=subprocess.run([sys.executable,'-B','-m',
            'research.act_eval_suffix_kaggle_20261026.prospective_mainline004_prefix_order.host_runtime',
            'host','--config',str(config)],capture_output=True,text=True,timeout=10)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('Exact new host source binding required',result.stderr)

    def test_synthetic_prefix_frames_are_sanitized_and_kept(self):
        with tempfile.TemporaryDirectory(dir=n.REPORT) as tmp:
            path=Path(tmp)/'bootstrap.log'
            path.write_text('  File "/private/secret/runner.py::original_bootstrap_revision003", line 99, in execute\n'
                '  File "/private/secret/preload.py", line 12, in ensure\n'
                '  File "/private/secret/restore.py", line 55, in validate_plan\n'
                'ValueError: secret-token-value\n')
            value=diagnostics.log_summary(path)
            self.assertEqual([x['file'] for x in value['traceback_frames']],['runner.py','preload.py','restore.py'])
            self.assertNotIn('secret',json.dumps(value))

    def test_direct_child_with_cold_only_pythonpath_can_import_bound_overlay(self):
        overlay=n.revision_overlay()
        prefix='research/act_eval_suffix_kaggle_20261026/prospective_mainline004_prefix_order/'
        with tempfile.TemporaryDirectory(dir=n.REPORT) as tmp:
            root=Path(tmp);cold=root/'cold';over=root/'overlay';cold.mkdir();over.mkdir()
            for source in n.original.old.COLD.rglob('*.py'):
                target=cold/source.relative_to(n.original.old.COLD)
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
            for name,row in overlay.items():
                target=over/name;target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(row['body'].encode())
            entry=over/prefix/'runner.py';revision=over/prefix/'REVISION.json'
            result=subprocess.run([sys.executable,'-B','-s','-P',str(entry),'job',
                '--base',str(cold),'--binding-sha',n.original.sha(revision)],
                cwd=cold,env=dict(os.environ,PYTHONPATH=str(cold)),
                capture_output=True,text=True,timeout=20)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('JOB_CONFIG.json',result.stderr)
            self.assertIn('FileNotFoundError',result.stderr)
            self.assertNotIn('ModuleNotFoundError',result.stderr)
            self.assertFalse((cold/'LAUNCHER.claim').exists())
