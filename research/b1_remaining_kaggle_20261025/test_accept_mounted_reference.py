"""Actual tiny CPU capsule/archives; all provider and release evidence is fake."""
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha,digest
from research.pusht_formal_act_20261024.portable_unit.state import save,fingerprint
from research.b1_exposure_screen_20261025.supervisor import archive_closed
from .accept_mounted_reference import audit
from .mounted_reference import ROLE,SCOPE
from .gpu_qualification import FIELDS
from .prepare_unit import ROOT,TIMING


class MountedAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.packet=self.root/'packet';self.packet.mkdir()
        self.prepared=self.root/'prepared';self.prepared.mkdir()
        self.child=self.root/'child';self.output=self.child/'result';self.output.mkdir(parents=True)
        self.download=self.root/'download';self.download.mkdir()
        self.original=dict(identity='reference CPU fixture',step=2,sampled_windows=8,
            model={'weight':torch.ones(2)},optimizer={'state':{'step':torch.tensor(2.)}},
            sampler={'fixture':2},stats={'fixture':'stats'},recipe={'fixture':'CPU'},
            precision='fp32',scheduler=None,scaler=None,platform={'fixture':'CPU'},elapsed=12.25,
            rng=dict(python=random.Random(1).getstate(),numpy=np.random.RandomState(1).get_state(),
                     torch=torch.Generator().manual_seed(1).get_state(),cuda=[torch.zeros(16,dtype=torch.uint8)]),
            validation_history=[])
        save(self.packet/'state.pt',self.original)
        reference=dict(schema='b1.qualified-reference.v1',role=ROLE,scope=SCOPE,
            formal_predecessor=False,formal_updates=0,step=2,sampled_windows=8,
            field_fingerprints={k:fingerprint(self.original[k]) for k in FIELDS},
            target_runtime_revision_sha256='a'*64,original_owner=dict(boot_id='original fixture VM'),
            runtime=self.original['platform'],capsule_sha256=sha(self.packet/'state.pt'),
            capsule_bytes=(self.packet/'state.pt').stat().st_size)
        atomic(self.packet/'B1_REFERENCE.json',reference)
        files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in self.packet.iterdir()}
        package=dict(schema='b1.predecessor-input.v1',role=ROLE,scope=SCOPE,files=files,
            private=True,version=1,automatic_replay=False,model_input_admitted=False)
        package['packet_id']=digest(package);package['dataset_ref']='lotus30/mounted-reference-fixture'
        atomic(self.packet/'PACKET.json',package)
        atomic(self.packet/'dataset-metadata.json',dict(id=package['dataset_ref'],licenses=[dict(name='CC0-1.0')]))
        pin=dict(reference_sha256=sha(self.packet/'B1_REFERENCE.json'),
            capsule_sha256=sha(self.packet/'state.pt'),capsule_bytes=(self.packet/'state.pt').stat().st_size,
            target_runtime_revision_sha256='a'*64)
        self.nb=dict(cells=[dict(cell_type='code',source=['REFERENCE_PIN='+repr(pin)+'\nprint("CPU fixture only")\n'])])
        atomic(self.prepared/'notebook.ipynb',self.nb)
        source_patch=patch('research.b1_remaining_kaggle_20261025.accept_mounted_reference.NOTEBOOK_SHA',
                           sha(self.prepared/'notebook.ipynb'))
        source_patch.start();self.addCleanup(source_patch.stop)
        binding=dict(scope=SCOPE,status='MOUNTED_REFERENCE_PREPARED_NOT_ADMITTED',timing=TIMING,
            automatic_replay=False,policy_constructions=1,validation_calls=1,optimizer_calls=0,formal_updates=0,native_calls=0,
            notebook_sha256=sha(self.prepared/'notebook.ipynb'),packet_id=package['packet_id'],dataset_ref=package['dataset_ref'],
            target_runtime_revision_sha256='a'*64,pin=pin)
        atomic(self.prepared/'BINDING.json',binding)
        self.submission=dict(kernelId=321,versionNumber=1,ref='/code/lotus30/mounted-reference-fixture')
        source=dict(metadata=dict(id=321,currentVersionNumber=1,ref=self.submission['ref']),blob=dict(source=json.dumps(self.nb)))
        self.snapshot=dict(before=copy.deepcopy(source),after=copy.deepcopy(source),status=dict(status='COMPLETE'))
        self.owner=dict(pid=123,start_ticks=42,boot_id='new CPU fixture VM')
        keys=('construction_attempts','restore_returns','validation_attempts','validation_returns','save_returns',
              'optimizer_calls','formal_updates','native_calls')
        counts=[('INTENT',(0,0,0,0,0,0,0,0)),('CONSTRUCTION_STARTED',(1,0,0,0,0,0,0,0)),
                ('RESTORED',(1,1,0,0,0,0,0,0)),('VALIDATION_STARTED',(1,1,1,0,0,0,0,0)),
                ('TERMINAL',(1,1,1,1,1,0,0,0))]
        for name,counters in counts:
            row=dict(scope=SCOPE,owner=self.owner,automatic_replay=False,**dict(zip(keys,counters)))
            if name=='TERMINAL':row.update(status='COMPLETE',elapsed_s=10.0)
            atomic(self.output/(name+'.json'),row)
        atomic(self.output/'REFERENCE.json',reference);atomic(self.output/'RUNTIME.json',reference['runtime'])
        atomic(self.output/'VALIDATION_RESULT.json',dict(step=2,l1=.125))
        self.value=copy.deepcopy(self.original);self.value.update(elapsed=15.,validation_history=[dict(step=2,l1=.125)])
        save(self.output/'state.pt',self.value)
        atomic(self.output/'QUALIFICATION.json',dict(scope=SCOPE,status='MOUNTED_REFERENCE_LOCAL_PASS_NOT_FORMAL_ADMISSION',
            reference_sha256=binding['pin']['reference_sha256'],target_runtime_revision_sha256='a'*64,
            optimizer_calls=0,formal_updates=0,native_calls=0,provider_persistence_verified=False,
            validation_l1=.125,field_fingerprints={k:fingerprint(self.value[k]) for k in FIELDS},
            capsule=dict(step=2,sha256=sha(self.output/'state.pt'),bytes=(self.output/'state.pt').stat().st_size)))
        self.phase(self.child,1800,10.4)
        atomic(self.child/'CHILD_STARTED.json',dict(pid=123))
        for name,seconds in [('setup',390),('input-verification',300),('archive-operation',90)]:
            self.phase(self.download/name,seconds,1.0)
        atomic(self.download/'LEASE.json',dict(scope=SCOPE,provider_seconds=2400,release_reserve_seconds=30,
            target_runtime_revision_sha256='a'*64,elapsed_seconds=20.0))
        self.release=self.root/'RELEASE.json';now=datetime.now(timezone.utc).isoformat()
        atomic(self.release,dict(schema='doastra.kaggle.release-confirmation.v1',kernel_ref='lotus30/mounted-reference-fixture',
            kernel_id=321,version=1,observed_utc=now,public_api_observed_utc=now,release_confirmed=True,
            browser_terminal='Complete',browser_active_events=0,public_api_status='COMPLETE',
            kernel_deleted=False,resubmitted=False))

    def phase(self,folder,seconds,elapsed):
        atomic(folder/'SUPERVISOR_INTENT.json',dict(seconds=seconds,shutdown_grace=30,automatic_replay=False))
        atomic(folder/'CHILD_EXIT.json',dict(returncode=0,timed_out=False,forced_kill=False,elapsed_seconds=elapsed))

    def edit(self,path,**changes):
        value=read(path);value.update(changes);atomic(path,value,replace=True)

    def accept(self,release=None):
        archive=self.download/'RESULTS.tar'
        # Only this test-owned temporary archive is replaced to model rehashed corruption.
        archive.unlink(missing_ok=True)
        atomic(self.download/'ARCHIVE.json',archive_closed(self.child,archive),replace=True)
        return audit(self.prepared,self.packet,self.download,self.submission,self.snapshot,release=release)

    def test_actual_cpu_archive_accepts_state_without_implying_release_or_formal_training(self):
        value=self.accept()
        self.assertTrue(value['mounted_reference_state_verified']);self.assertFalse(value['resource_release_verified'])
        self.assertFalse(value['formal_campaign_admitted']);self.assertFalse(value['training_throughput_qualified'])
        self.assertEqual(value['optimizer_calls'],0)
        self.assertTrue(self.accept(self.release)['resource_release_verified'])

    def test_new_provider_version_and_changed_source_are_rejected(self):
        self.snapshot['after']['metadata']['currentVersionNumber']=2
        with self.assertRaisesRegex(ValueError,'source/version'):self.accept()
        self.snapshot['after']['metadata']['currentVersionNumber']=1
        self.snapshot['after']['blob']['source']=json.dumps(dict(cells=[dict(cell_type='code',source=['print(1)'])]))
        with self.assertRaisesRegex(ValueError,'source/version'):self.accept()

    def test_wrong_submission_ref_and_metadata_ref_are_rejected(self):
        original=self.submission['ref'];self.submission['ref']='/code/lotus30/another-job'
        with self.assertRaisesRegex(ValueError,'source/version'):self.accept()
        self.submission['ref']=original
        self.snapshot['after']['metadata']['ref']='/code/lotus30/another-job'
        with self.assertRaisesRegex(ValueError,'source/version'):self.accept()

    def test_input_pin_must_match_executable_source(self):
        binding=read(self.prepared/'BINDING.json');binding['pin']['capsule_sha256']='f'*64
        atomic(self.prepared/'BINDING.json',binding,replace=True)
        with self.assertRaisesRegex(ValueError,'actual frozen input pin'):self.accept()

    def test_running_or_cancelled_provider_cannot_qualify(self):
        for status in ('RUNNING','CANCEL_ACKNOWLEDGED','ERROR'):
            self.snapshot['status']['status']=status
            with self.assertRaisesRegex(ValueError,'not COMPLETE'):self.accept()

    def test_consumed_optimizer_call_and_foreign_worker_rejected(self):
        self.edit(self.output/'TERMINAL.json',optimizer_calls=1)
        with self.assertRaisesRegex(ValueError,'counters/owner'):self.accept()
        self.edit(self.output/'TERMINAL.json',optimizer_calls=0)
        self.edit(self.child/'CHILD_STARTED.json',pid=777)
        with self.assertRaisesRegex(ValueError,'foreign worker'):self.accept()

    def test_rehashed_changed_model_and_invalid_rng_rejected(self):
        self.value['model']['weight'][0]=2
        torch.save(self.value,self.output/'state.pt')
        self.edit(self.output/'QUALIFICATION.json',capsule=dict(step=2,sha256=sha(self.output/'state.pt'),
            bytes=(self.output/'state.pt').stat().st_size),field_fingerprints={k:fingerprint(self.value[k]) for k in FIELDS})
        with self.assertRaisesRegex(ValueError,'training state changed'):self.accept()
        self.value['model']['weight'][0]=1;self.value['rng']['cuda']=[]
        torch.save(self.value,self.output/'state.pt')
        self.edit(self.output/'QUALIFICATION.json',capsule=dict(step=2,sha256=sha(self.output/'state.pt'),
            bytes=(self.output/'state.pt').stat().st_size),field_fingerprints={k:fingerprint(self.value[k]) for k in FIELDS})
        with self.assertRaisesRegex(ValueError,'single-device RNG'):self.accept()

    def test_total_envelope_and_phase_timeout_fail(self):
        self.edit(self.download/'LEASE.json',elapsed_seconds=2370)
        with self.assertRaisesRegex(ValueError,'release reserve'):self.accept()
        self.edit(self.download/'LEASE.json',elapsed_seconds=20)
        self.edit(self.download/'archive-operation/CHILD_EXIT.json',timed_out=True)
        with self.assertRaisesRegex(ValueError,'supervisor failed'):self.accept()

    def test_stop_artifact_and_nonzero_active_events_fail(self):
        (self.output/'STOP').write_text('fixture STOP')
        with self.assertRaisesRegex(ValueError,'STOP or partial'):self.accept()
        (self.output/'STOP').unlink()
        self.edit(self.release,browser_active_events=1)
        with self.assertRaisesRegex(ValueError,'observed provider release'):self.accept(self.release)

    def test_validation_history_corruption_rejected(self):
        self.value['validation_history']=[dict(step=3,l1=.125)]
        torch.save(self.value,self.output/'state.pt')
        self.edit(self.output/'QUALIFICATION.json',capsule=dict(step=2,sha256=sha(self.output/'state.pt'),
            bytes=(self.output/'state.pt').stat().st_size))
        with self.assertRaisesRegex(ValueError,'Validation history'):self.accept()


if __name__=='__main__':unittest.main()
