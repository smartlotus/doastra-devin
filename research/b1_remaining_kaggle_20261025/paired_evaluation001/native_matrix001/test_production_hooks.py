"""Production code against byte-accurate local Store doubles; no cloud calls."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import os
import tempfile
import time
import unittest
from unittest.mock import patch
from . import production_hooks as p
from .contract import sha, read
from .execution import immutable
from .test_evaluation_job import job_fixture, REG


class ProductionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.run=self.root/'run';self.run.mkdir();self.job=job_fixture();self.puts=[]
        self.search=dict(files=[])
        outer=self
        class Objects:
            parent='actual_test_namespace'
            def __init__(self):
                self.api=SimpleNamespace(request=lambda *a,**k:SimpleNamespace(json=lambda:outer.search,close=lambda:None))
            def put(self,path,generation,cap,closeout=False):
                if Path(path).stat().st_size>cap:raise ValueError('cap')
                outer.puts.append((str(path),generation,closeout))
                return dict(tier=p.TIER,file_id='CPU_STORE_DOUBLE',parent_id=self.parent,
                            bytes=Path(path).stat().st_size,sha256=sha(path))
        self.boundary=SimpleNamespace(base=self.root/'exchange',inflight=False,closeout_only=False,ensure=lambda:None,
                                     controlled=SimpleNamespace(objects=Objects()))
        self.staging=dict(deployment=str(self.root/'deployment'),max_small_archive_bytes=1024**2,
                          max_result_archive_bytes=10*1024**2,min_free_bytes=1,termination_grace_seconds=1,python='frozen-python')
        self.hooks=p.ProductionHooks(self.job,REG,self.staging,self.run,self.boundary,started_epoch=time.time())
        self.exchange=patch.object(p,'restore_exchange');self.exchange.start()
        self.io=patch.dict('sys.modules',{'io_common':SimpleNamespace(bounded=lambda seconds:nullcontext())});self.io.start()

    def tearDown(self):self.io.stop();self.exchange.stop();self.temp.cleanup()

    def reservation(self):
        immutable(self.run/'JOB.json',self.job);immutable(self.run/'REGISTRATION.json',REG)
        immutable(self.run/'STAGING.json',self.staging)
        immutable(self.run/'JOB_STARTED.json',dict(deadline_epoch=self.hooks.deadline,job_id=self.job['job_id']))
        self.hooks.reserve_job(self.run/'JOB_STARTED.json',self.job)

    def test_actual_reservation_scope_and_marker_use_original_store(self):
        self.reservation()
        self.assertEqual(len(self.puts),2)
        self.assertEqual(read(self.run/'JOB_PROVIDER_RECEIPT.json')['sha256'],sha(self.run/'JOB_STARTED.json'))

    def test_cold_vm_existing_or_incomplete_search_never_puts(self):
        for result in (dict(files=[dict(id='old',name='old')]),dict(files=[],nextPageToken='more')):
            with self.subTest(result=result):
                self.search=result
                if not (self.run/'JOB_STARTED.json').exists():
                    immutable(self.run/'JOB_STARTED.json',dict(deadline_epoch=self.hooks.deadline))
                with self.assertRaises((ValueError,RuntimeError)):
                    self.hooks.reserve_job(self.run/'JOB_STARTED.json',self.job)
                self.assertEqual(self.puts,[])

    def test_full_diagnostic_archive_verifies_actual_record_bytes(self):
        from .evaluation_job import verify_full_diagnostic
        base=self.run/'model';base.mkdir();out=base/'model_offline16';out.mkdir()
        names=['OPENED.json','RESULT.json']+[f'FRAME_{i:02d}_{kind}.json' for i in range(16) for kind in ('STARTED','RESULT')]
        for name in names:immutable(out/name,dict(original=name))
        terminal=base/'DIAGNOSTIC_FINISHED.json';immutable(terminal,dict(exit_code=0))
        ref=self.hooks.persist_diagnostic(base,terminal)
        verify_full_diagnostic(base,ref)
        self.assertEqual(len(self.puts),1)
        self.assertEqual(read(out/'PROVIDER_RECEIPT.json')['sha256'],sha(base/ref['archive_path']))

    def test_failed_diagnostic_archive_still_uploaded_without_result_ref(self):
        base=self.run/'model';base.mkdir();out=base/'model_offline16';out.mkdir()
        immutable(out/'FRAME_00_STARTED.json',dict(frame=0))
        terminal=base/'DIAGNOSTIC_FINISHED.json';immutable(terminal,dict(exit_code=2))
        self.assertIsNone(self.hooks.persist_diagnostic(base,terminal))
        self.assertTrue((base/'delivery/PROVIDER.json').exists())

    def test_archive_excludes_credentials_and_input_weights(self):
        import tarfile
        base=self.run/'diagnostics'/'model';base.mkdir(parents=True)
        for tree in ('private','first_inference','deployment','offline_inputs'):
            folder=base/tree;folder.mkdir();(folder/'secret.bin').write_bytes(b'sensitive')
        (base/'native').mkdir();immutable(base/'native/WORKER_RESULT.json',dict(status='UNKNOWN'))
        terminal=self.run/'JOB_FINISHED.json';immutable(terminal,dict(status='UNKNOWN'))
        # Nested unexpected private files must be excluded from job closeout.
        self.hooks.persist_job(self.run,terminal)
        archive=self.run/'closeout/delivery/FULL_RESULT.tar'
        with tarfile.open(archive) as stream:
            self.assertTrue(any(n.endswith('WORKER_RESULT.json') for n in stream.getnames()))
            self.assertFalse(any('secret' in n for n in stream.getnames()))

    def test_link_tree_rejects_existing_destination(self):
        src=self.root/'src';src.mkdir();(src/'model').write_bytes(b'original')
        dest=self.root/'copy';p.link_tree(src,dest)
        self.assertEqual((dest/'model').read_bytes(),b'original')
        with self.assertRaises(FileExistsError):p.link_tree(src,dest)

    def test_missing_deadline_budget_never_starts_child(self):
        self.hooks.deadline=time.time()-1
        path=self.root/'source';path.write_bytes(b'test')
        with self.assertRaises(TimeoutError):self.hooks.publish(path,'generation',100)
        self.assertEqual(self.puts,[])

    def test_unresolved_child_blocks_archive_even_without_owner_receipt(self):
        base=self.run/'model';base.mkdir();(base/'supervised').mkdir()
        immutable(base/'supervised/UNRESOLVED_CHILD.json',dict(child=None))
        with self.assertRaisesRegex(RuntimeError,'closure unresolved'):
            self.hooks.persist_diagnostic(base,base/'FINISHED.json')
        self.assertEqual(self.puts,[])

    def test_descendant_identity_mismatch_never_signals(self):
        from . import process_tree
        with patch.object(process_tree,'proc',return_value=dict(pid=321,start_ticks=8)),\
             patch.object(process_tree.os,'kill') as kill:
            process_tree.signal_owned({321:dict(pid=321,start_ticks=7)},15)
        kill.assert_not_called()

if __name__=='__main__':unittest.main()
