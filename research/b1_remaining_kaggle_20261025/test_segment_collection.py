"""Real CPU archive/export integration; no ACT training or provider calls."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha,digest
from research.b1_exposure_screen_20261025.supervisor import archive_closed
from .test_segment_acceptance import AcceptanceTests
from .provider_lifecycle import create,save_once,read_state
from .segment_controller import initialize,load,request_stop
from .segment_collection import record_observation,collect_local,TIMING,BASE_SHA
from .segment_operation import save_next_once


class CollectionTests(unittest.TestCase):
    def setUp(self):
        # Reuse the existing actual tiny torch capsule and journal fixture.
        self.fx=AcceptanceTests('test_complete_fixture_archive_has_distinct_persistence_tier')
        self.identity=dict(bootstrap_sha256=BASE_SHA,renderer_sha256='b'*64,overlay={},timing=TIMING)
        self.fx.revision=digest(self.identity)
        self.fx.setUp();self.addCleanup(self.fx.doCleanups)
        self.root=self.fx.root;self.prepared=self.root/'prepared';self.prepared.mkdir()
        self.nb={'cells':[{'cell_type':'code','source':['print("CPU fixture")\n']}]}
        atomic(self.prepared/'notebook.ipynb',self.nb)
        self.binding=dict(self.identity,status='SEGMENT003_PREPARED_NOT_ADMITTED',
            notebook_sha256=sha(self.prepared/'notebook.ipynb'),runtime_revision_sha256=self.fx.revision,
            unit=self.fx.unit,predecessor=None)
        atomic(self.prepared/'BINDING.json',self.binding)
        self.lifecycle=self.root/'lifecycle'
        create(self.lifecycle,unit=self.fx.unit,kernel_ref='lotus30/unit003',
            notebook_sha256=self.binding['notebook_sha256'],runtime_revision_sha256=self.fx.revision,
            budget_seconds=2400,budget_snapshot_sha256='d'*64)
        self.snapshot=dict(metadata=dict(id=123,currentVersionNumber=1),blob=dict(source=json.dumps(self.nb)))
        self.controller=self.root/'CONTROLLER.json'
        initialize(self.controller,contract=self.fx.contract,prefix=self.fx.prefix,
                   runtime_revision_sha256=self.fx.revision,budget=105600)
        save_next_once(self.controller,self.prepared,self.lifecycle,
            lambda:dict(kernelId=123,versionNumber=1,ref='/code/lotus30/unit003'),
            contract=self.fx.contract,prefix=self.fx.prefix)
        self.download=self.root/'download';self.download.mkdir()
        for name in ['INTENT.json','TERMINAL.json']:
            path=self.fx.child/'result'/name;value=read(path);value['seconds']=1800
            path.write_text(json.dumps(value))
        path=self.fx.child/'SUPERVISOR_INTENT.json';value=read(path);value['seconds']=1800
        path.write_text(json.dumps(value))
        atomic(self.download/'ARCHIVE.json',archive_closed(self.fx.child,self.download/'RESULTS.tar'))
        for phase,seconds in [('setup',390),('input-verification',300),('archive-operation',90)]:
            atomic(self.download/phase/'SUPERVISOR_INTENT.json',dict(seconds=seconds,shutdown_grace=30,automatic_replay=False))
            atomic(self.download/phase/'CHILD_EXIT.json',dict(returncode=0,timed_out=False,forced_kill=False,elapsed_seconds=.1))

    def observe(self,status='COMPLETE'):
        return record_observation(self.prepared,self.lifecycle,self.snapshot,dict(status=status),self.snapshot)

    def collect(self):
        return collect_local(self.prepared,self.lifecycle,self.download,self.root/'accepted',self.controller,
                             reference=self.fx.reference)

    def test_real_archive_exports_next_mount_without_advancing_controller(self):
        self.observe();result=self.collect()
        self.assertEqual(result['optimizer_updates'],0)
        self.assertEqual(sha(self.root/'accepted/state.pt'),result['capsule_sha256'])
        self.assertEqual(read(self.root/'accepted/B1_PREDECESSOR_ACCEPTANCE.json'),result)
        self.assertEqual(load(self.controller)['next_index'],0)
        self.assertEqual(read_state(self.lifecycle)['status'],'COLLECTED_READY_FOR_ACCEPTANCE')
        self.assertEqual(self.collect(),result)

    def test_newer_provider_version_rejected_without_terminal_write(self):
        later=copy.deepcopy(self.snapshot);later['metadata']['currentVersionNumber']=2
        with self.assertRaisesRegex(ValueError,'version/source'):
            record_observation(self.prepared,self.lifecycle,self.snapshot,dict(status='COMPLETE'),later)
        self.assertFalse((self.lifecycle/'TERMINAL.json').exists())

    def test_changed_provider_source_rejected(self):
        later=copy.deepcopy(self.snapshot);nb=copy.deepcopy(self.nb);nb['cells'][0]['source']=['print("changed")']
        later['blob']['source']=json.dumps(nb)
        with self.assertRaisesRegex(ValueError,'version/source'):
            record_observation(self.prepared,self.lifecycle,later,dict(status='COMPLETE'),later)

    def test_cancelled_or_running_never_admits_outputs(self):
        with self.assertRaisesRegex(ValueError,'not terminal'):self.observe('RUNNING')
        self.observe('CANCEL_ACKNOWLEDGED')
        with self.assertRaisesRegex(ValueError,'COMPLETE lifecycle'):self.collect()

    def test_outer_phase_timeout_blocks_acceptance(self):
        self.observe();path=self.download/'archive-operation/CHILD_EXIT.json'
        value=read(path);value['timed_out']=True;path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError,'outer phase'):self.collect()
        self.assertFalse((self.root/'accepted').exists())

    def test_stop_preserves_completed_result_without_successor(self):
        self.observe();request_stop(self.controller)
        self.collect()
        self.assertTrue(load(self.controller)['stop_requested'])
        self.assertEqual(load(self.controller)['next_index'],0)

    def test_observation_reconciles_existing_source_and_terminal(self):
        self.observe();self.observe()
        self.assertEqual(read_state(self.lifecycle)['status'],'TERMINAL_COMPLETE')

    def test_conflicting_existing_export_is_not_overwritten(self):
        self.observe();self.collect();capsule=self.root/'accepted/state.pt'
        capsule.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Exported capsule differs'):self.collect()
        self.assertEqual(capsule.read_bytes(),b'changed')

    def test_interrupted_capsule_copy_never_publishes_partial_state(self):
        self.observe()
        def partial(source,destination):
            destination.write(source.read(10))
            raise RuntimeError('fixture copy interruption')
        with patch('research.b1_remaining_kaggle_20261025.segment_collection.shutil.copyfileobj',side_effect=partial):
            with self.assertRaisesRegex(RuntimeError,'copy interruption'):self.collect()
        self.assertFalse((self.root/'accepted/state.pt').exists())
        # A process crash may leave an owned temporary file; it is never read as
        # state or deleted to unlock a run. A fresh verified copy can publish.
        orphan=self.root/'accepted'/('.state.'+'f'*32+'.tmp');orphan.write_bytes(b'partial')
        result=self.collect()
        self.assertEqual(sha(self.root/'accepted/state.pt'),result['capsule_sha256'])
        self.assertEqual(orphan.read_bytes(),b'partial')


if __name__=='__main__':unittest.main()
