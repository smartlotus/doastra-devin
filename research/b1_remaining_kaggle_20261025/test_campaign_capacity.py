import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from research.pusht_formal_act_20261024.portable_unit.manifest import sha
from .campaign_capacity import check, ACCEPTED, METADATA_SLACK_BYTES


class CapacityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.unit = dict(id='dose30_seed886102/step2000', fresh_initialization=False,
                         kind='RESTORE_TRAIN_VALIDATE_SAVE', restore_from='dose30_seed886102/step1000')
        self.export = self.root/'accepted'; self.export.mkdir()
        self.capsule = self.export/'state.pt'; self.capsule.write_bytes(b'state' * 100)
        self.archive = self.root/'RESULTS.tar'; self.archive.write_bytes(b'archive' * 100)
        self.receipt = dict(status=ACCEPTED, provider_artifact_verified=True,
                            capsule_bytes=self.capsule.stat().st_size, capsule_sha256=sha(self.capsule),
                            archive_bytes=self.archive.stat().st_size, archive_sha256=sha(self.archive),
                            unit=dict(id=self.unit['restore_from'], fresh_initialization=False))
        self.save_receipt()

    def save_receipt(self):
        (self.export/'B1_PREDECESSOR_ACCEPTANCE.json').write_text(json.dumps(self.receipt))

    def run_check(self, free, **kwargs):
        args=dict(reference_export=self.export, reference_archive=self.archive,
                  previous_export=self.export, headroom_bytes=1024)
        args.update(kwargs)
        with patch('research.b1_remaining_kaggle_20261025.campaign_capacity.shutil.disk_usage',
                   return_value=SimpleNamespace(free=free)):
            return check(self.root, self.unit, **args)

    def test_exact_byte_boundary_and_shortfall(self):
        reserve=4*500+2*700+500+METADATA_SLACK_BYTES
        floor=1024+reserve
        for free, decision in ((floor-1,False),(floor,True),(floor+1,True)):
            with self.subTest(free=free):
                value=self.run_check(free)
                self.assertEqual(value['next_unit_admissible'],decision)
                self.assertEqual(value['next_unit_reserve_bytes'],reserve)
                self.assertEqual(value['shortfall_bytes'],max(0,floor-free))

    def test_changed_source_size_and_same_size_corruption_rejected(self):
        for content in (b'changed', b'x'*500):
            self.capsule.write_bytes(content)
            with self.assertRaises(ValueError):self.run_check(10**10)

    def test_missing_or_unknown_reference_rejected(self):
        with self.assertRaises(FileNotFoundError):
            self.run_check(10**10,reference_export=self.root/'missing')
        self.receipt['status']='UNVERIFIED';self.save_receipt()
        with self.assertRaises(ValueError):self.run_check(10**10)

    def test_changed_archive_rejected(self):
        self.archive.write_bytes(b'partial')
        with self.assertRaises(ValueError):self.run_check(10**10)

    def test_wrong_predecessor_or_reference_shape_rejected(self):
        self.unit['restore_from']='other/step1000'
        with self.assertRaises(ValueError):self.run_check(10**10)
        self.unit['restore_from']=self.receipt['unit']['id']
        self.receipt['unit']['fresh_initialization']=True;self.save_receipt()
        with self.assertRaises(ValueError):self.run_check(10**10)

    def test_fresh_initialization_has_no_predecessor_replication(self):
        self.unit.update(id='dose120_seed886102/initial0',fresh_initialization=True,
                         kind='INITIALIZE_VALIDATE_SAVE')
        self.receipt['unit']['fresh_initialization']=True;self.save_receipt()
        result=self.run_check(10**10,previous_export=None)
        self.assertEqual(result['components']['predecessor_copies'],0)
        self.assertEqual(result['next_unit_reserve_bytes'],2*700+500+METADATA_SLACK_BYTES)

    def test_wait_is_read_only_and_does_not_make_unit_directory(self):
        before={str(p):p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        result=self.run_check(0)
        self.assertEqual(result['status'],'LOCAL_CAPACITY_WAIT_NO_SUBMISSION')
        self.assertEqual(before,{str(p):p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        self.assertFalse((self.root/'unit002').exists())
        self.assertFalse(result['controller_mutated'])
        self.assertFalse(result['provider_mutated'])

    def test_invalid_policy_or_measurement_rejected(self):
        for headroom in (0,-1,True,1.5):
            with self.subTest(headroom=headroom),self.assertRaises(ValueError):
                self.run_check(10**10,headroom_bytes=headroom)
        with self.assertRaises(ValueError):self.run_check(-1)


if __name__=='__main__':unittest.main()
