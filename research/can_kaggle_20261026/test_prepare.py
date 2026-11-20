import unittest
from unittest.mock import patch
import prepare as p
import deploy


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.rows = [p.read(p.ROOT / x) for x in (p.COMBINED, p.CPU, p.RELEASE, p.COMPUTE)]

    def test_actual_originals(self):
        _, result, refs = p.inspect()
        self.assertEqual(result['training_qualification_remaining_updates'], 0)
        self.assertEqual(result['retained_compute_metadata_verified'], 43)
        self.assertGreater(len(refs), 25)

    def test_reject_reset_counts(self):
        self.rows[0]['actual_counts']['actual_optimizer_updates'] = 0
        with self.assertRaises(ValueError): p.reconcile(*self.rows)

    def test_reject_wrong_capsule(self):
        self.rows[1]['audit']['verified'][0]['sha256'] = '0' * 64
        with self.assertRaises(ValueError): p.reconcile(*self.rows)

    def test_reject_nonindependent_read(self):
        self.rows[1]['audit']['verified'][0]['started_epoch'] = 0
        with self.assertRaises(ValueError): p.reconcile(*self.rows)

    def test_reject_wrong_release_owner(self):
        self.rows[2]['release']['endpoint'] = 'wrong-owner'
        with self.assertRaises(ValueError): p.reconcile(*self.rows)

    def test_reject_readback_work(self):
        self.rows[1]['audit']['native_calls'] = 1
        with self.assertRaises(ValueError): p.reconcile(*self.rows)

    def test_reject_unsafe_paths(self):
        for value in ('../secret', '/absolute', 'C:/secret', 'a\\b'):
            with self.assertRaises(ValueError): p.safe(p.ROOT, value)

    def test_package_and_no_dispatch(self):
        packet = p.ROOT / 'reports/can_kaggle_20261026/package002'
        self.assertEqual(len(deploy.verify(packet)), 39)
        result = deploy.preflight(packet)
        self.assertFalse(result['native_dispatch_allowed'])
        self.assertFalse(result['optimizer_dispatch_allowed'])

    def test_wrong_manifest_rejected(self):
        packet = p.ROOT / 'reports/can_kaggle_20261026/package002'
        manifest = p.read(packet / 'MEMBERS.json')
        manifest[next(iter(manifest))]['sha256'] = '0' * 64
        with patch.object(deploy, 'read', return_value=manifest):
            with self.assertRaises(ValueError): deploy.verify(packet)

    def test_out_of_scope_staging_rejected(self):
        packet = p.ROOT / 'reports/can_kaggle_20261026/package002'
        with self.assertRaises(ValueError): deploy.stage(packet, p.ROOT / 'reports/not-assigned')


if __name__ == '__main__':
    unittest.main()
