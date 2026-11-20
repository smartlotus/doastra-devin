"""Exercise the ordered follow path without provider mutations."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'research/ab_a'))
import follow_a03_matrix as follower


class FollowTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root/'CONTRACT.json').write_text(json.dumps(dict(contract_id='fixed')))
        self.publisher = SimpleNamespace(allowed=Mock(), writer=lambda path: nullcontext())
        self.operator = SimpleNamespace(PASS='PASS', publisher=self.publisher, launch=Mock(
            return_value=dict(kernelId=2, versionNumber=1)))
        self.freezer = SimpleNamespace(ROOT=self.root, canonical=lambda value: 'fixed',
                                      preceding_roots=Mock(), prepare_shard=Mock())
        self.accepted = dict(status='PASS', compute=dict(provider_status='COMPLETE', kernel_id=1),
            archive=dict(provider_readback='FULL_BYTE_SHA256_PASS'), result=dict(units_attempted=72))
        self.archive = Mock(return_value=self.accepted)
        self.observe = Mock(return_value=self.accepted['compute'])

        def reload(module):
            if module is self.operator:
                import os
                index = os.environ['AB_A_MATRIX_SHARD']
                module.FOLDER = self.root/index
                module.PUBLISH = module.FOLDER/'ci_publisher'
                module.RUN_ID = 'run'+index
            return module

        for p in (patch.dict(sys.modules, freeze_a03_matrix=self.freezer, operate_a03_matrix=self.operator),
                  patch.object(follower.importlib, 'reload', side_effect=reload),
                  patch.object(follower, 'observe_compute', self.observe),
                  patch.object(follower, 'accept_archive', self.archive),
                  patch.object(follower, 'check_quota'), patch.object(follower, 'event'), patch.dict('os.environ')):
            p.start()
            self.addCleanup(p.stop)

    def marker(self, shard, name):
        folder = self.root/str(shard)
        folder.mkdir(exist_ok=True)
        (folder/name).write_text('{}')

    def test_accept_existing_before_launching_unsubmitted_successor(self):
        self.marker(1, 'SAVE_RESPONSE.json')
        self.assertEqual(follower.follow(None, 1, 2, 'fixed', 'source', 60), 0)
        self.freezer.preceding_roots.assert_called_once()
        self.freezer.prepare_shard.assert_called_once()
        self.operator.launch.assert_called_once()
        self.assertEqual(self.archive.call_count, 2)

    def test_uncertain_save_never_resubmits(self):
        self.marker(1, 'SAVE_ATTEMPT.json')
        with self.assertRaisesRegex(RuntimeError, 'existing Kaggle Save'):
            follower.follow(None, 1, 2, 'fixed', 'source', 60)
        self.operator.launch.assert_not_called()

    def test_incomplete_science_can_accept_archive_and_stops_successor(self):
        self.marker(1, 'SAVE_RESPONSE.json')
        self.accepted['status'] = 'INCOMPLETE'
        with self.assertRaisesRegex(RuntimeError, 'scientific disposition'):
            follower.follow(None, 1, 2, 'fixed', 'source', 60)
        self.archive.assert_called_once()
        self.operator.launch.assert_not_called()

    def test_tls_read_failure_waits_for_same_read_without_issuing_save(self):
        from requests.exceptions import SSLError

        action = Mock(side_effect=[SSLError('fixture'), 'same read result'])
        with patch.object(follower, 'delay') as delay:
            self.assertEqual(follower.read_with_retries(action, 50), 'same read result')
        delay.assert_called_once_with(50)
        self.operator.launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
