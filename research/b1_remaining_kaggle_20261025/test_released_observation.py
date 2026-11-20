"""Actual local lifecycle publication from released snapshots; no provider access."""
import copy
import json
import unittest
from unittest.mock import patch
from . import test_batch_mode as fixture
from . import batch_mode,segment_collection as collection
from .provider_lifecycle import create,submit,read_state
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha,digest

class ReleasedObservationTests(unittest.TestCase):
    sample=fixture.BatchTests.sample
    def setUp(self):
        fixture.BatchTests.setUp(self)
        identity=dict(bootstrap_sha256=collection.BASE_SHA,renderer_sha256='b'*64,overlay={},timing=collection.TIMING)
        binding=dict(identity,status='SEGMENT003_PREPARED_NOT_ADMITTED',unit={'id':'fixture'},
                     notebook_sha256=sha(self.nb),runtime_revision_sha256=digest(identity))
        atomic(self.root/'BINDING.json',binding)
        self.lifecycle=self.root/'lifecycle'
        create(self.lifecycle,unit=binding['unit'],kernel_ref=self.sub['ref'],
               notebook_sha256=binding['notebook_sha256'],runtime_revision_sha256=binding['runtime_revision_sha256'],
               budget_seconds=collection.TIMING['provider_seconds'],budget_snapshot_sha256='c'*64)
        submit(self.lifecycle,**self.sub)
        values=iter([self.sample(0),self.sample(35)])
        receipt=batch_mode.closeout(self.root,self.sub,self.nb,self.policy,
                                   lambda *a,**kw:json.dumps(next(values)),sleep=lambda _:None)
        self.release=self.root/'RELEASE.json';atomic(self.release,receipt)
    def observe(self):
        return collection.observe_released_batch(self.root,self.lifecycle,self.release,self.policy)
    def reject(self):
        with self.assertRaises(ValueError):self.observe()
        self.assertFalse((self.lifecycle/'SOURCE.json').exists())
        self.assertFalse((self.lifecycle/'TERMINAL.json').exists())
    def test_legitimate_snapshots_publish_without_network_and_reenter(self):
        with patch.object(collection.subprocess,'run',side_effect=AssertionError('network subprocess forbidden')),patch('socket.socket',side_effect=AssertionError('network forbidden')):
            self.observe();self.observe()
        self.assertEqual(read_state(self.lifecycle)['status'],'TERMINAL_COMPLETE')
        self.assertTrue(read(self.lifecycle/'SOURCE.json')['source_verified'])
        self.assertEqual(read(self.lifecycle/'TERMINAL.json')['kernel_id'],123)
    def test_changed_release_identity_and_hash_reject(self):
        original=read(self.release)
        for key,value in [('version',2),('evidence_sha256','0'*64),('notebook_sha256','0'*64),('public_api_status','ERROR')]:
            with self.subTest(key=key):
                atomic(self.release,dict(original,**{key:value}),replace=True);self.reject()
    def test_changed_policy_reject(self):
        atomic(self.policy,dict(batch_mode.POLICY,automatic_replay=True),replace=True);self.reject()
    def test_changed_original_sample_reject(self):
        p=self.root/'BATCH_TERMINAL_0.json';sample=read(p);sample['quota']['time_used']=90
        atomic(p,sample,replace=True);self.reject()
    def test_rehashed_source_version_and_quota_still_reject(self):
        evidence=self.root/'BATCH_CLOSEOUT_EVIDENCE.json';original=read(evidence);receipt=read(self.release)
        for variant in ('source','version','quota'):
            samples=copy.deepcopy(original)
            if variant=='source':samples[-1]['after']['blob']['source']=json.dumps(dict(cells=[dict(cell_type='code',source=['changed=1'])]))
            elif variant=='version':samples[-1]['before']['metadata']['currentVersionNumber']=2
            else:samples[-1]['quota']['time_reserved']=1
            atomic(evidence,samples,replace=True)
            for n,sample in enumerate(samples):atomic(self.root/f'BATCH_TERMINAL_{n}.json',sample,replace=True)
            atomic(self.release,dict(receipt,evidence_sha256=sha(evidence)),replace=True)
            with self.subTest(variant=variant):self.reject()
    def test_changed_local_notebook_reject(self):
        atomic(self.nb,dict(cells=[]),replace=True);self.reject()

if __name__=='__main__':unittest.main()
