import json
import tempfile
import unittest
from pathlib import Path
from .test_continuation import ROOT,CONTRACT,DECISION,MANIFEST
from .continuation import factory,FIRST
from .closeout import audit
from .small_bundle import prepare,materialize
from research.pusht_formal_eval_20261024.ledger import read,digest,file_sha,durable_new


class CloseoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)/'remote';self.contract=read(CONTRACT);self.decision=read(DECISION)
        self.manifest=read(MANIFEST);self.ledger=factory(ROOT,self.contract,self.manifest)(self.base/'work/evaluation',self.contract)
        self.deployment=dict(notebook_uuid='11111111-1111-4111-8111-111111111111',boot_id='22222222-2222-4222-8222-222222222222')
        self.context=dict(task_id='fixture',notebook_uuid=self.deployment['notebook_uuid'])
        self.worker=dict(pid=10,start_ticks=11,boot_id=self.deployment['boot_id'])
        self.launcher=dict(pid=12,start_ticks=13,boot_id=self.deployment['boot_id'])
        self.final=dict(context=self.context,worker=self.worker,launcher=self.launcher,
            counts=dict(SUCCESS=0,FAILURE=0,INVALID_INITIAL=0,UNKNOWN_OPEN_NO_REPLAY=1,NOT_RUN=383),
            status='PAUSED_AT_EPISODE_BOUNDARY',continuation_sha256=digest(self.manifest),deployment_identity=self.deployment)
        durable_new(self.base/'FINAL.json',self.final)
        for name,child in [('WORKER_EXIT.json',self.worker),('JOB_EXIT.json',self.launcher)]:
            durable_new(self.base/name,dict(child=child,exit_code=0,stdout_closed=True))

    def check(self,base=None):
        return audit(base or self.base,self.contract,self.decision,self.context,self.worker,self.launcher,
            manifest=self.manifest,evidence_root=ROOT,deployment_identity=self.deployment)

    def test_return_roundtrip_preserves_external_unknown_and_no_secrets(self):
        (self.base/'private').mkdir();(self.base/'private/access.json').write_text('{"fixture_secret":true}')
        parts=Path(self.tmp.name)/'parts';returned=Path(self.tmp.name)/'returned'
        prepare(self.base,parts,self.context);evidence=materialize(parts,returned,self.context)
        self.assertIn('work/evaluation/CONTINUATION.json',evidence['files'])
        self.assertNotIn('private/access.json',evidence['files'])
        result=self.check(returned)
        self.assertEqual(result['denominator'],384);self.assertEqual(result['historical_unknown'],1)
        self.assertEqual(result['completed'],0);self.assertFalse(result['scientific_inference_ready'])

    def test_new_unknown_and_fake_historical_open_refuse_release(self):
        self.ledger.open(self.ledger.next_unit()['id'])
        with self.assertRaises(ValueError):self.check()
        durable_new(self.ledger.directory(FIRST)/'OPEN.json',{'fake':True})
        with self.assertRaises(ValueError):self.check()

    def test_false_complete_claim_and_wrong_boot_refused(self):
        self.final['status']='COMPLETE_FIXED384';(self.base/'FINAL.json').write_text(json.dumps(self.final))
        with self.assertRaises(ValueError):self.check()
        self.final['status']='PAUSED_AT_EPISODE_BOUNDARY';self.final['deployment_identity']={}
        (self.base/'FINAL.json').write_text(json.dumps(self.final))
        with self.assertRaises(ValueError):self.check()

    def test_committed_suffix_result_requires_same_vm_qualification(self):
        unit=self.ledger.next_unit();self.ledger.open(unit['id']);d=self.ledger.directory(unit['id'])
        row=dict(unit,outcome='FAILURE',success=False);durable_new(d/'RESULT.json',row)
        for kind,name in [('OPEN','OPEN_PROVIDER.json'),('RESULT','PROVIDER.json')]:
            sha=file_sha(d/'OPEN.json') if kind=='OPEN' else 'b'*64
            size=(d/'OPEN.json').stat().st_size if kind=='OPEN' else 1024
            intent=dict(unit=unit,contract_sha256=digest(self.contract),generation='eval384_'+digest([digest(self.contract),unit['id'],kind]),sha256=sha,bytes=size)
            durable_new(d/(kind+'_UPLOAD_INTENT.json'),intent)
            durable_new(d/name,dict(intent,tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',file_id=kind))
        self.ledger.commit(unit['id'],'FAILURE',row,['RESULT.json','OPEN_PROVIDER.json','PROVIDER.json'])
        self.final['counts'].update(FAILURE=1,NOT_RUN=382);(self.base/'FINAL.json').write_text(json.dumps(self.final))
        with self.assertRaises(FileNotFoundError):self.check()
        qdir=self.base/'work/qualification'
        durable_new(qdir/'RESULT.json',dict(status='FOUR_MODEL_NATIVE_PREFIX_PASS',contract_sha256=digest(self.contract),decision_sha256=digest(self.decision)))
        intent=dict(generation='eval384-qualification-'+digest([self.contract,self.decision,self.manifest['continuation_id'],self.deployment]),sha256='d'*64,bytes=2048)
        durable_new(self.base/'work/QUALIFICATION_UPLOAD_INTENT.json',intent)
        durable_new(self.base/'work/QUALIFICATION_PROVIDER.json',dict(contract_sha256=digest(self.contract),decision_sha256=digest(self.decision),deployment_identity=self.deployment,
            files={'RESULT.json':file_sha(qdir/'RESULT.json')},provider=dict(intent,tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',file_id='qualification')))
        result=self.check();self.assertEqual(result['completed'],1);self.assertEqual(result['counts']['UNKNOWN_OPEN_NO_REPLAY'],1)
