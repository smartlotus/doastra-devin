import tempfile
from pathlib import Path
import unittest
from .prepare_packet import inventory,prepare,ROOT
from research.pusht_act_pool_20261021.portable_unit.manifest import atomic,sha

class InventoryTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'.runtime/mx_formal_archive_20261024/tests';base.mkdir(parents=True,exist_ok=True)
        tmp=tempfile.TemporaryDirectory(dir=base);self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        atomic(self.root/'MX_CONTRACT.json',{'fixture':'metadata only'})
        atomic(self.root/'INPUT_DOWNLOADS.json',{})
        atomic(self.root/'ASSEMBLED.json',dict(status='ACTUAL_MX_INPUT_METADATA_BOUND_CLOUD_RESTORE_PENDING',contract_sha256=sha(self.root/'MX_CONTRACT.json')))
    def test_actual_contract_is_included(self):
        names=inventory(self.root);self.assertIn('MX_CONTRACT.json',names);self.assertIn('INPUT_DOWNLOADS.json',names)
    def test_changed_contract_refused(self):
        (self.root/'MX_CONTRACT.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'contract changed'):inventory(self.root)
    def test_private_file_refused(self):
        (self.root/'.private').mkdir();(self.root/'.private/access.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'Private/runtime'):inventory(self.root)
    def test_checkpoint_refused(self):
        (self.root/'checkpoint.pt').write_bytes(b'fixture')
        with self.assertRaisesRegex(ValueError,'binary/runtime'):inventory(self.root)
    def test_nested_output_refused_before_creation(self):
        with self.assertRaisesRegex(ValueError,'non-nested'):prepare(self.root,self.root/'output')
        self.assertFalse((self.root/'output').exists())
        with self.assertRaisesRegex(ValueError,'non-nested'):prepare(self.root,self.root)

if __name__=='__main__':unittest.main()
