import json
from pathlib import Path
import tempfile
import unittest
import hashlib
from . import entry,build

ROOT=Path(__file__).resolve().parents[3]
REPORT=ROOT/'reports/project_status_20261028/act_cloud026'


class Tests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory(dir=REPORT);self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def test_budget_consumes_bootstrap(self):
        self.assertEqual(entry.budgets(100,400),dict(setup_seconds=599,total_seconds=1487))
        with self.assertRaises(TimeoutError):entry.budgets(100,1000)
    def test_short_expiry_and_master_refused(self):
        from research.pusht_formal_act_20261024.runtime_assets.drive_transport import SCOPES
        value=dict(access_token='fixture',expires_at_epoch=2000,scopes=SCOPES)
        entry.validate_short(value,500,now=1000)
        with self.assertRaises(ValueError):entry.validate_short(value,950,now=1000)
        with self.assertRaises(ValueError):entry.validate_short(dict(value,refresh_token='forbidden'),100,now=1000)
    def test_collect_excludes_payload_and_slot(self):
        worker=self.root/'worker';worker.mkdir();(worker/'payload').mkdir();(worker/'payload/model.pt').write_bytes(b'x'*100)
        (worker/'short.json').write_text('secret');(worker/'TERMINAL.json').write_text('{}')
        rows=entry.collect(worker,self.root,self.root/'out','secret')
        self.assertEqual([r['path'] for r in rows],['TERMINAL.json'])
        (worker/'ROWS.jsonl').write_text('secret')
        with self.assertRaises(ValueError):entry.collect(worker,self.root,self.root/'reject','secret')
    def test_build_hash_pinned_and_notebook(self):
        packet=ROOT/'.runtime/act_source_imitation025/source'
        result=build.build(packet,self.root/'built')
        self.assertLess(result['archive_bytes'],3*1024**2)
        self.assertFalse((self.root/'built/act019_cloud026.ipynb').exists())
        compile(build.BOOTSTRAP,'fixture','exec')
        fake=self.root/'fake';fake.mkdir();(fake/'PACKET.json').write_text('{}')
        with self.assertRaises(ValueError):build.build(fake,self.root/'bad')
    def test_missing_real_readback_cannot_emit(self):
        with self.assertRaises(FileNotFoundError):
            build.emit_notebook(self.root,self.root/'launch',readback_receipt=self.root/'no-real-readback.json',
                receipt_sha256='0'*64,dataset_ref='lotus30/act026-access/1',mount='/kaggle/input/datasets/lotus30/act026-access/access.json',
                expires_at_epoch=9999999999,source_sha256='0'*64)
        self.assertFalse((self.root/'launch').exists())
    def test_short_mount_hash_rejected_before_parse(self):
        path=self.root/'access.json';path.write_text('{}')
        with self.assertRaisesRegex(ValueError,'SHORT_MOUNT_SHA'):entry.read_short(path,'0'*64,100)


if __name__=='__main__':unittest.main()
