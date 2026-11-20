import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from . import root as r

class Checks(unittest.TestCase):
    def setUp(self):
        r.OUT.mkdir(parents=True,exist_ok=True);self.temp=tempfile.TemporaryDirectory(dir=r.OUT);self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name);(self.base/'submission').mkdir();(self.base/'rendered').mkdir()
        self.patch=patch.object(r,'BASE',self.base);self.patch.start();self.addCleanup(self.patch.stop)
        self.nb=dict(nbformat=4,nbformat_minor=5,metadata={},cells=[dict(cell_type='code',source=['a=1\n'],metadata={},outputs=[],execution_count=None)])
        r.save(self.base/'rendered/act019_cloud026.ipynb',self.nb)
        r.save(self.base/'PLAN.json',dict(source_sha256=r.original.ARCHIVE_SHA,science_plan_sha256=r.original.PLAN_SHA,total_seconds=1200,enable_gpu=False,enable_tpu=False))
        op=self.base/'submission'
        r.save(op/'ACTUAL_SAVE_RESPONSE.json',dict(kernelId=r.ACTUAL_ID,versionNumber=1,ref='/code/'+r.ACTUAL))
        r.save(op/'INTENT.json',dict(ref=r.original.REF,version=1,automatic_replay=False,plan_sha256=r.sha(self.base/'PLAN.json'),notebook_sha256=r.sha(self.base/'rendered/act019_cloud026.ipynb')))
        r.save(op/'DISPATCH_CLOCK.json',dict(total_seconds=1200,submitted_at_epoch=time.time()-10))
        r.save(op/'UNKNOWN.json',dict(status='UNKNOWN_RECONCILE_ONLY'))
        self.source=self.base/'source.json';self.snapshot=dict(metadata=dict(id=r.ACTUAL_ID,currentVersionNumber=1,ref='/code/'+r.ACTUAL,isPrivate=True),blob=dict(source=json.dumps(self.nb)))
        r.save(self.source,self.snapshot);self.receipt=self.base/'RECONCILED.json'

    def test_exact_full_source_reconcile_and_isolated_observe_release(self):
        original_ref=r.original.REF;r.reconcile(self.source,self.receipt);m=r.configured(self.receipt)
        self.assertEqual(m.REF,r.ACTUAL);self.assertEqual(r.original.REF,original_ref)
        observer=m.observer();self.assertEqual(observer.KERNEL,r.ACTUAL);self.assertIn(1200,observer.observe.__code__.co_consts)
        self.assertIn('^contact052/',observer.OUTPUT_CODE)
        s=r.read(self.base/'submission/ACTUAL_SAVE_RESPONSE.json')
        self.assertFalse(m.classify_release(s,self.snapshot,dict(status='COMPLETE'))['release_verified'])
        with self.assertRaises(FileExistsError):r.reconcile(self.source,self.receipt)

    def test_foreign_id_private_or_notebook_refused(self):
        for mutate in (lambda x:x['metadata'].update(id=42),lambda x:x['metadata'].update(isPrivate=False),lambda x:x['metadata'].update(ref='lotus30/foreign'),lambda x:x['blob'].update(source=json.dumps(dict(self.nb,metadata={'changed':True})))):
            x=copy.deepcopy(self.snapshot);mutate(x);p=self.base/('bad'+str(len(list(self.base.glob('bad*'))))+'.json');r.save(p,x)
            with self.assertRaises(ValueError):r.proof(p)

    def test_preserved_clock_and_unknown_pins_refuse_later_change(self):
        r.reconcile(self.source,self.receipt)
        (self.base/'submission/UNKNOWN.json').write_text(json.dumps(dict(status='UNKNOWN_RECONCILE_ONLY',changed=True)))
        with self.assertRaises(ValueError):r.configured(self.receipt)

if __name__=='__main__':unittest.main()
