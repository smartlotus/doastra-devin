"""Real file closure checks; provider and neural execution are external."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from publish_assets import prepare, sha

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / 'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021'


class FileBoundary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT/'reports/colab_maintenance_20261021/storage')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.asset = self.root/'asset.bin'
        self.asset.write_bytes(b'real independent asset\x00\x01')
        self.namespace = self.root/'namespace.json'
        self.namespace.write_bytes((D/'qualification/model_namespaces_v2/namespace-act_time.json').read_bytes())
        self.request = dict(transport_path=str(D/'drive_transport_models_v2.py'),
            transport_sha256=sha(D/'drive_transport_models_v2.py'),
            namespace_path=str(self.namespace), namespace_sha256=sha(self.namespace),
            line='act_time', generation='file-closure-001',
            asset=dict(path=str(self.asset), sha256=sha(self.asset), bytes=self.asset.stat().st_size))

    def test_real_relocated_files(self):
        module, manifest, source = prepare(self.request)
        self.assertEqual(manifest['line'], 'act_time')
        self.assertEqual(source.read_bytes(), self.asset.read_bytes())
        self.assertIn('mx01', module.LINES)

    def test_wrong_size_or_changed_bytes_refused(self):
        self.request['asset']['bytes'] += 1
        with self.assertRaises(ValueError): prepare(self.request)
        self.request['asset']['bytes'] -= 1
        self.asset.write_bytes(b'x'*self.asset.stat().st_size)
        with self.assertRaises(ValueError): prepare(self.request)

    def test_wrong_namespace_refused(self):
        self.request['line'] = 'mx01'
        with self.assertRaises(ValueError): prepare(self.request)

    def test_frozen_old_transport_refuses_new_line(self):
        path = D/'drive_transport.py'
        self.request.update(transport_path=str(path), transport_sha256=sha(path))
        with self.assertRaises(ValueError): prepare(self.request)

    def test_source_or_namespace_fingerprint_refused(self):
        self.request['transport_sha256'] = '0'*64
        with self.assertRaises(ValueError): prepare(self.request)
        self.request['transport_sha256'] = sha(D/'drive_transport_models_v2.py')
        self.namespace.write_text('{}', encoding='utf8')
        with self.assertRaises(ValueError): prepare(self.request)

    def test_superseded_bundle_case_refused(self):
        evidence = self.root/'evidence.json'
        asset = self.request['asset']
        evidence.write_text(json.dumps(dict(bundle=dict(case_id='r4',
            sha256=asset['sha256'], bytes=asset['bytes']))), encoding='utf8')
        self.request.update(evidence_path=str(evidence),
            evidence_sha256=sha(evidence), case_id='r3')
        with self.assertRaises(ValueError): prepare(self.request)
        self.request['case_id'] = 'r4'
        prepare(self.request)


if __name__ == '__main__': unittest.main()
