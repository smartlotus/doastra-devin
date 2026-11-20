import os
import json
import unittest
from unittest.mock import patch
from scripts.maintenance.test_b1_archive_cache import RestoreTests
from scripts.maintenance.b1_archive_cache import restore
from scripts.maintenance.b1_archive_cache_policy import CachePolicy,offline_readback

class PolicyTests(unittest.TestCase):
    setUp=RestoreTests.setUp
    def policy(self):
        restore(self.root,self.archive,self.plan,self.out)
        return CachePolicy(self.root,self.archive,self.plan,self.out,self.root/'policy',lambda:None)
    def test_evict_restore_and_original_archive(self):
        p=self.policy();self.assertEqual(p.evict()['released_bytes'],self.plan['bytes'])
        self.assertTrue(self.archive.exists());self.assertFalse(any(x.exists() for x in p.targets))
        self.assertEqual(p.evict()['status'],'ALREADY_EVICTED')
        with p.ensure_materialized() as v:self.assertEqual(v['identity']['links'],4)
    def test_interrupted_rename_rolls_back(self):
        p=self.policy()
        def fail(event):raise RuntimeError('simulated stop')
        with self.assertRaises(RuntimeError):p.evict(after_event=fail)
        self.assertEqual(p.evict()['status'],'INTERRUPTED_EVICTION_ROLLED_BACK')
        self.assertTrue(all(x.exists() for x in p.targets))
    def test_interrupted_unlink_recovers_all_aliases(self):
        p=self.policy()
        def fail(event):
            if event=='unlink':raise RuntimeError('simulated stop')
        with self.assertRaises(RuntimeError):p.evict(after_event=fail)
        with p.ensure_materialized() as v:self.assertEqual(v['identity']['links'],4)
    def test_extra_alias_and_bad_archive_refused(self):
        p=self.policy();os.link(p.targets[0],self.root/'extra')
        with self.assertRaises(ValueError):p.evict()
        (self.root/'extra').unlink();self.archive.write_bytes(b'bad archive')
        with self.assertRaises(ValueError):p.evict()
        self.assertTrue(all(x.exists() for x in p.targets))
    def test_consumer_holds_eviction_lock(self):
        p=self.policy()
        with p.ensure_materialized():
            with self.assertRaises(OSError):p.evict()
    def test_gate_refuses_before_rename(self):
        p=self.policy()
        def deny():raise ValueError('active boundary')
        p.gate=deny
        with self.assertRaises(ValueError):p.evict()
        self.assertTrue(all(x.exists() for x in p.targets))
    def test_failed_consumer_never_releases(self):
        p=self.policy()
        with patch.object(p,'evict') as eviction:
            with self.assertRaises(FileNotFoundError):
                offline_readback(p,self.root/'missing',self.root/'missing',self.root/'missing',release_cache=True)
            eviction.assert_not_called()
        self.assertTrue(all(x.exists() for x in p.targets))
    def test_offline_consumers_under_lock_release_after(self):
        self.plan['source_acceptance_sha256']='f'*64
        p=self.policy()
        prepared=self.root/'prepared.json';prepared.write_text(json.dumps(dict(unit={},runtime_revision_sha256='revision')))
        packet=dict(packet_id='packet',files={'state.pt':dict(bytes=self.plan['bytes'],sha256=self.plan['sha256'])})
        rb=self.root/'readback.json';rb.write_text(json.dumps(dict(status='PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED',**packet)))
        def bound(*args):
            with self.assertRaises(OSError):p.evict()
            return dict(source_acceptance_sha256='f'*64)
        with patch('research.b1_remaining_kaggle_20261025.predecessor_input.bind',side_effect=bound),patch('research.b1_remaining_kaggle_20261025.dataset_transport.validate',return_value=packet):
            value=offline_readback(p,self.root/'receipt',prepared,rb,release_cache=True)
        self.assertEqual(value['release']['status'],'EVICTED_ARCHIVE_RETAINED')
        self.assertFalse(any(x.exists() for x in p.targets))

if __name__=='__main__':unittest.main()
