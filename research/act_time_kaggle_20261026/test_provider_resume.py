"""Offline fixtures only: synthetic IDs are explicitly not live evidence."""
import json
from pathlib import Path
import unittest
import uuid
from research.act_time_kaggle_20261026.prepare import ROOT, sha
from research.act_time_kaggle_20261026.provider_resume import Publisher, TIER, continuation, verify_restored_receipt
from research.act_time_kaggle_20261026.prospective import validate_plan


class FakeAPI:
    def __init__(self):
        self.calls = []
        self.count = None

    def verify_bytes(self, file_id, digest, size):
        self.calls.append((file_id, digest, size))
        return size if self.count is None else self.count


class FakeStore:
    def __init__(self):
        self.api = FakeAPI()
        self.calls = []
        self.tier = TIER
        self.identifier = 'SYNTHETIC_OFFLINE_ONLY'

    def put(self, path, line, generation, digest, size):
        self.calls.append((line, generation, digest, size))
        return dict(file_id=self.identifier, tier=self.tier, sha256=digest, bytes=size)


class ProviderResumeTests(unittest.TestCase):
    def setUp(self):
        self.folder = ROOT / 'reports/act_time_kaggle_20261026/offline_fixtures' / uuid.uuid4().hex
        self.folder.mkdir(parents=True)
        self.file = self.folder / 'SYNTHETIC.txt'
        self.file.write_text('Offline synthetic provider fixture, not scientific evidence.')
        self.store = FakeStore()
        self.boundaries = []
        self.publisher = Publisher(self.store, 'stable-generation', self.boundaries.append)
        self.contract = json.loads((ROOT / '.runtime/kaggle_adapter_20261024/act_time_packet_bound024/CONTRACT_METADATA_BOUND.json').read_text())

    def test_original_put_and_readback_interface(self):
        receipt = self.publisher.put(self.file, 'probe')
        self.assertEqual(self.store.calls[0][0:2], ('act_time', 'stable-generation-probe'))
        self.assertEqual(self.store.api.calls[0][0], 'SYNTHETIC_OFFLINE_ONLY')
        self.assertEqual(self.boundaries, ['persist-probe'])
        self.assertTrue(verify_restored_receipt(self.store.api, self.file, receipt))

    def test_local_tier_or_missing_id_never_accepted(self):
        self.store.tier = 'KAGGLE_LOCAL_FULL_BYTE_SHA256'
        with self.assertRaises(ValueError): self.publisher.put(self.file, 'probe')
        self.store.tier, self.store.identifier = TIER, None
        with self.assertRaises(ValueError): self.publisher.put(self.file, 'probe')
        self.assertEqual(self.store.api.calls, [])

    def test_corrupt_provider_readback_rejected(self):
        self.store.api.count = 0
        with self.assertRaisesRegex(ValueError, 'length'): self.publisher.put(self.file, 'probe')

    def test_restore_bytes_tamper_rejected(self):
        receipt = self.publisher.put(self.file, 'probe')
        self.file.write_text('tampered synthetic fixture')
        with self.assertRaises(ValueError): verify_restored_receipt(self.store.api, self.file, receipt)

    def test_old_boot_ticket_cannot_resume(self):
        with self.assertRaisesRegex(ValueError, 'Current-boot'):
            continuation(self.folder, self.contract, dict(status='PROSPECTIVE_QUALIFICATION_PASS', boot_id='old'), 'new', {})

    def test_prospective_budget_cannot_expand(self):
        plan = json.loads((ROOT / 'research/act_time_kaggle_20261026/PROSPECTIVE_QUALIFICATION_001.json').read_text())
        validate_plan(plan, self.contract, 'SYNTHETIC_BOOT')
        plan['model_loads'] = 2
        with self.assertRaises(ValueError): validate_plan(plan, self.contract, 'SYNTHETIC_BOOT')


if __name__ == '__main__':
    unittest.main()
