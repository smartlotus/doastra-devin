"""Harmless tests: metadata choices and admission rejection, no ML imports."""
import importlib.util
from pathlib import Path
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

prepare = load('prepare')
probe = load('probe')

class RuntimeContractTests(unittest.TestCase):
    def test_cloud_build_preserved(self):
        inv = prepare.inventory(prepare.read(prepare.BASE))
        self.assertEqual(inv['torchvision']['version'], '0.25.0+cu128')
        self.assertEqual(inv['torch']['version'], '2.10.0+cu128')
        self.assertNotIn('num2words', inv)
        self.assertNotIn('tokenizers', inv)

    def test_linux_tokenizer_artifact(self):
        p = prepare.ROOT / 'reports/b1_second_task_20261028/smol_cpu047/metadata_tokenizers_0.22.2.json'
        row = prepare.artifact(prepare.read(p), lambda x: x['filename'] == 'tokenizers-0.22.2-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl')
        self.assertEqual(row['sha256'], '369cc9fc8cc10cb24143873a0d95438bb8ee257bb80c71989e3ee290e8d72c67')
        with self.assertRaises(ValueError):
            prepare.artifact(prepare.read(p), lambda x: False)

    def test_receipt_is_required(self):
        with self.assertRaises(ValueError):
            probe.validate_receipt({}, {'stage': 'runtime_import_config_only'}, __file__, __file__)

    def test_overlay_binding_and_frozen_package_rejection(self):
        prepare.OUT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='fixture_', dir=prepare.OUT) as folder:
            root = Path(folder)
            for name, version in [('transformers','4.57.6'), ('tokenizers','0.22.2')]:
                d = root / (name + '-' + version + '.dist-info')
                d.mkdir()
                (d/'METADATA').write_text('Name: '+name+'\nVersion: '+version+'\n', encoding='utf-8')
            before = probe.overlay_digest(root)
            (root/'tokenizers').mkdir()
            (root/'tokenizers'/'fixture.py').write_text('identity=1', encoding='utf-8')
            self.assertNotEqual(before, probe.overlay_digest(root))
            (root/'torch').mkdir()
            with self.assertRaises(ValueError):
                probe.overlay_digest(root)

    def test_source_budget_and_freshness(self):
        contract = {'stage': 'runtime_import_config_only'}
        valid = dict(owner='Root', stage=contract['stage'], contract_sha256=probe.sha(__file__), probe_sha256=probe.sha(__file__),
                     issued_epoch=time.time()-1, expires_epoch=time.time()+30, wall_seconds=120, optimizer_updates=0,
                     model_constructions=0, **{k: 'fixture evidence' for k in ['runtime_id','single_writer_evidence',
                         'storage_reserve_evidence','quota_evidence','release_boundary','restored_asset_hash_receipt']})
        probe.validate_receipt(valid, contract, __file__, __file__)
        for update in [dict(probe_sha256='0'*64), dict(optimizer_updates=1), dict(issued_epoch=0), dict(quota_evidence='')]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                probe.validate_receipt(dict(valid, **update), contract, __file__, __file__)

if __name__ == '__main__':
    unittest.main(verbosity=2)
