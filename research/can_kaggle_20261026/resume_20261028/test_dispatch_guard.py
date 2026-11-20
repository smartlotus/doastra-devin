import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from research.can_kaggle_20261026.resume_20261028 import successor as s

class GuardTests(unittest.TestCase):
    def setUp(self):
        parent=s.REPORT/'guard021_fixtures'
        parent.mkdir(exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name)
        (self.base/'NATIVE_CONTRACT.json').write_text('{}')
        self.digest=s.sha(self.base/'NATIVE_CONTRACT.json')
    def test_stop_arrives_during_admission(self):
        (self.base/'STOP').write_text('stop')
        with self.assertRaises(ValueError):s.recheck_after_admission(self.base,self.digest,9999999999)
        self.assertFalse((self.base/'DISPATCH_RESERVED.json').exists())
    def test_contract_changes_during_admission(self):
        (self.base/'NATIVE_CONTRACT.json').write_text('{"changed":true}')
        with self.assertRaises(ValueError):s.recheck_after_admission(self.base,self.digest,9999999999)
    def test_original_deadline_not_extended(self):
        with patch.object(s.time,'time',return_value=100):
            with self.assertRaises(TimeoutError):s.recheck_after_admission(self.base,self.digest,100)
            s.recheck_after_admission(self.base,self.digest,101)
    def test_concurrent_reservation_rejected(self):
        (self.base/'DISPATCH_RESERVED.json').write_text('{}')
        with self.assertRaises(ValueError):s.recheck_after_admission(self.base,self.digest,9999999999)

if __name__=='__main__':unittest.main()
