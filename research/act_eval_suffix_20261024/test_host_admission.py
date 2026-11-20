import json
import tempfile
import unittest
from pathlib import Path
from .host import ROOT,validate
from research.pusht_formal_eval_20261024.ledger import read,file_sha


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'binding.json'
        self.binding=read(ROOT/'reports/pusht_formal_eval_20261024/suffix001/HOST_BINDING_DRAFT_003.json')

    def check(self):
        self.path.write_text(json.dumps(self.binding))
        return validate(self.path,require_access=False)

    def test_actual_packet_and_host_static_admission(self):
        self.check()

    def test_old_packet_is_rejected_even_with_matching_summary_hash(self):
        self.binding['source_packet_path']='.runtime/act_eval_suffix_20261024/packet001/SOURCE_PACKET.tar'
        self.binding['source_packet_sha256']=file_sha(ROOT/self.binding['source_packet_path'])
        self.binding['prepared_packet_path']='.runtime/act_eval_suffix_20261024/packet001/SUFFIX_PREPARED.json'
        self.binding['prepared_packet_sha256']=file_sha(ROOT/self.binding['prepared_packet_path'])
        with self.assertRaisesRegex(ValueError,'Sealed cloud consumer differs'):self.check()

    def test_wrong_prepared_receipt_hash_rejected(self):
        self.binding['prepared_packet_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'Frozen input differs'):self.check()
