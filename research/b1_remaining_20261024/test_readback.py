import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from . import test_training_delivery as delivery_fixture
from .training_delivery import save
from .readback import accept, validate_archive, sha, PARENT


class ReadbackTests(unittest.TestCase):
    def setUp(self):
        fixture = delivery_fixture.DeliveryTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.base = fixture.base
        fixture.write('deployment/manifest.json', {})
        self.context = dict(task_id='B1-NEXT-PAIRED120-20261024', owner_thread='fixture-owner',
                            endpoint='fixture-endpoint', notebook_uuid='fixture-uuid', source_packet_sha256='a'*64)
        def put(path, *args, **kwargs):
            return dict(file_id='fixture-output', line='b1', parent_id=PARENT,
                        tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK', sha256=sha(path), bytes=path.stat().st_size)
        objects = SimpleNamespace(store=SimpleNamespace(private=self.base/'provider_private'), put=put)
        boundary = SimpleNamespace(base=self.base, inflight=False, ensure=lambda: None,
                                   controlled=SimpleNamespace(objects=objects))
        with patch('research.b1_remaining_20261024.training_delivery.create', return_value=(None, boundary)), \
                patch('research.b1_remaining_20261024.training_delivery.restore_exchange'):
            self.delivery = save(self.base, self.context, self.context)
        self.archive = self.base/'training_delivery/TRAINING_OUTPUTS.tar'
        self.started = dict(fixture.owner, process_group=10)
        self.ended = dict(child=fixture.owner, exit_code=0, stdout_closed=True)
        self.final = dict(self.context, status='B1_NEXT_MODEL_PROVIDER_SAVED_GROUP_CLOSED',
            child_exit=self.ended, child_tree=dict(original_child=fixture.owner, process_group=10,
                members=[], status='EXACT_CHILD_PROCESS_GROUP_EMPTY'), training_delivery=self.delivery,
            actual_formal_updates=10000, qualification_updates=3, development_episodes=0, release_eligible=False)

    def test_actual_output_archive_accepted_but_not_release_authority(self):
        self.assertEqual(accept(self.final, self.started, self.ended, self.context), self.delivery['provider'])
        result = validate_archive(self.archive, self.delivery)
        self.assertEqual(result['formal_optimizer_updates'], 10000)
        self.assertFalse(result['release_eligible'])

    def test_other_vm_identity_rejected(self):
        context = dict(self.context, notebook_uuid='different')
        with self.assertRaises(ValueError): accept(self.final, self.started, self.ended, context)

    def test_live_group_rejected(self):
        self.final['child_tree']['members'] = [10]
        with self.assertRaises(ValueError): accept(self.final, self.started, self.ended, self.context)

    def test_changed_download_bytes_rejected(self):
        with self.archive.open('r+b') as f:
            f.seek(1024); f.write(b'changed')
        with self.assertRaises(ValueError): validate_archive(self.archive, self.delivery)

    def test_final_summary_substitution_rejected(self):
        changed = copy.deepcopy(self.delivery)
        changed['historical_formal_updates_not_charged_here'] = 0
        with self.assertRaises(ValueError): validate_archive(self.archive, changed)

    def test_unverified_provider_tier_rejected(self):
        self.delivery['provider']['tier'] = 'UPLOAD_ONLY'
        with self.assertRaises(ValueError): accept(self.final, self.started, self.ended, self.context)
