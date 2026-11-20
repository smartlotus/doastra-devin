import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from . import notebook as n


class NotebookTests(unittest.TestCase):
    def setUp(self):
        n.REPORT.mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=n.REPORT)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_prepare_original_lifecycle_and_immutable_science(self):
        target = self.root/'prepared'
        result = n.prepare(target)
        self.assertEqual(result['status'], 'DRAFT_PREPARED_NO_PROVIDER_CALLS')
        plan = n.original.check(target)
        payload = n.original.read(target/'PAYLOAD_DRAFT.json')
        self.assertEqual(payload['config']['qualification_queries'], 4)
        self.assertEqual(payload['config']['eligible_episodes'], 376)
        self.assertEqual(payload['config']['wall_seconds'], 14390)
        self.assertEqual(payload['config']['provider_cap_seconds'], 14400)
        self.assertNotIn('grant', payload)
        self.assertNotIn('cap_raw', payload)
        self.assertNotEqual(payload['config']['context']['notebook_uuid'], n.original_payload()['config']['context']['notebook_uuid'])
        self.assertEqual(payload['input_ref'], n.original_payload()['input_ref'])
        self.assertIn('grant001/1', payload['grant_ref'])
        self.assertEqual(plan['diagnostics_sha256'], n.original.sha(n.HERE/'diagnostics.py'))
        draft = n.original.read(target/'notebook.DRAFT.ipynb')
        code = ''.join(draft['cells'][0]['source'])
        self.assertIn('DRAFT_NOT_FROZEN_NO_LAUNCH', code)
        self.assertFalse((target/'FROZEN.json').exists())
        payload['config']['eligible_episodes'] = 377
        with self.assertRaisesRegex(ValueError, 'counts/budget'):
            n.check_science(payload)

    def test_generated_cell_failure_keeps_kaggle_working_summary(self):
        # Same generated cell; only literal absolute mount/output roots map to fixture roots.
        home = self.root/'home'; base = self.root/'base'; base.mkdir(); home.mkdir()
        inputs = self.root/'kaggle/input/datasets'; mount = inputs/'fixture/input'; mount.mkdir(parents=True)
        bootstrap = mount/'bootstrap.py'
        bootstrap.write_text('import json\nfrom pathlib import Path\n'
            'def entry(payload,started):\n'
            '    base=Path(payload["config"]["worker_base"])\n'
            '    (base/"BOOTSTRAP_ERROR.json").write_text(json.dumps({"error_type":"RuntimeError","token":"TEST_SECRET_123"}))\n'
            '    raise RuntimeError("fixture failure")\n')
        payload = {'home': str(home), 'config': {'worker_base': str(base)},
                   'input_ref': 'fixture/input/1', 'bootstrap_sha256': n.original.sha(bootstrap)}
        cell = n.notebook(payload, 'fixture-nonce', ready=True)['cells'][0]
        tree = ast.parse(''.join(cell['source']))
        output = self.root/'kaggle/working/act_mainline004'
        class Roots(ast.NodeTransformer):
            def visit_Constant(self, node):
                if node.value == '/kaggle/input/datasets':
                    return ast.copy_location(ast.Constant(str(inputs)), node)
                if node.value == '/kaggle/working/act_mainline004':
                    return ast.copy_location(ast.Constant(str(output)), node)
                return node
        script = self.root/'cell.py'
        script.write_text(ast.unparse(Roots().visit(tree)), encoding='utf8')
        result = subprocess.run([sys.executable, '-B', str(script)], capture_output=True, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        summary = (output/'BOOTSTRAP_DIAGNOSTICS.json').read_text()
        self.assertNotIn('TEST_SECRET', summary)
        self.assertNotIn('diagnostic_source', summary)
        value = json.loads(summary)
        self.assertEqual(value['receipts']['BOOTSTRAP_ERROR.json']['error_type'], 'RuntimeError')
        self.assertEqual(value['logs']['base/bootstrap_stdout.log']['state'], 'MISSING')
        self.assertEqual(value['scientific_counts'], 'UNKNOWN_WITHOUT_ORIGINAL_RECEIPTS')
        self.assertLess(len(summary), 16384)
        (n.REPORT/'FAILURE_FIXTURE_SUMMARY.json').write_text(json.dumps(dict(
            status='LOCAL_GENERATED_CELL_FAILURE_FIXTURE_NOT_CLOUD', child_exit_code=result.returncode,
            output_location='fixture/kaggle/working/act_mainline004/BOOTSTRAP_DIAGNOSTICS.json',
            summary=value),indent=2)+'\n')

    def test_source_drift_and_missing_fresh_quota_refused(self):
        target = self.root/'prepared'; n.prepare(target)
        q = self.root/'quota.json'; q.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'quota/admission'):
            n.freeze(target, q)
        self.assertFalse((target/'notebook.ipynb').exists())
        self.assertFalse((target/'FROZEN.json').exists())

    def test_freeze_existing_lifecycle_with_synthetic_receipts(self):
        target=self.root/'prepared';n.prepare(target)
        payload=n.original.read(target/'PAYLOAD_DRAFT.json')
        for folder in ('grant/upload','grant_publish/readback'):
            (target/folder).mkdir(parents=True)
            (target/folder/'access.json').write_text(json.dumps(dict(
                access_token='NON_CREDENTIAL_TEST_FIXTURE',expires_at_epoch=time.time()+4000,scopes=[])))
        # Make exact identical fixture bytes, never real credentials/provider evidence.
        (target/'grant_publish/readback/access.json').write_bytes((target/'grant/upload/access.json').read_bytes())
        row=n.original.file_row(target/'grant/upload/access.json')
        n.original.save(target/'GRANT_IDENTITY.json',dict(file=row,expires_at_epoch=time.time()+4000))
        n.original.save(target/'grant_publish/READBACK.json',dict(status='PRIVATE_VERSION1_FULL_BYTES_VERIFIED',
            ref=payload['grant_ref'],files={'access.json':row}))
        q=self.root/'FIXTURE_QUOTA.json'
        n.original.save(q,dict(status='ACT_MAINLINE002_TIME_QUOTA_VERIFIED_ADMISSION_PENDING',
            time_quota_verified=True,provider_verified=False,provider_admission='PROVIDER_ADMISSION_PENDING',
            chosen_cap_seconds=14400,observed_epoch=time.time(),
            quota_seconds=dict(time_used=0,time_reserved=0,total_time_allowed=14400)))
        self.assertEqual(n.freeze(target,q)['status'],'FROZEN_NOT_SUBMITTED')
        n.original.check(target)
        frozen=n.original.read(target/'FROZEN.json')
        self.assertEqual(frozen['notebook_sha256'],n.original.sha(target/'notebook.ipynb'))
        self.assertEqual(frozen['cap'],14400)
        import nbformat
        nbformat.validate(nbformat.from_dict(n.original.read(target/'notebook.ipynb')))
        self.assertNotIn('NON_CREDENTIAL_TEST_FIXTURE',(target/'notebook.ipynb').read_text())


if __name__ == '__main__':
    unittest.main()
