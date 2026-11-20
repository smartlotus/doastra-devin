import unittest
from pathlib import Path
from . import test_ledger
from .ledger import Ledger, durable_new, read, digest, file_sha
from .closeout import audit
from .small_bundle import prepare, materialize, allowed


class CloseoutTests(unittest.TestCase):
    def setUp(self):
        f=test_ledger.LedgerTests();f.setUp();self.addCleanup(f.doCleanups)
        self.root=f.folder.parent;self.base=self.root/'remote';self.contract=f.contract
        self.ledger=Ledger(self.base/'work/evaluation',self.contract)
        self.context={'task_id':'local-fixture'}
        self.decision={'fixture':'qualification'}
        self.worker={'pid':10,'start_ticks':11,'boot_id':'fixture'}
        self.launcher={'pid':12,'start_ticks':13,'boot_id':'fixture'}
        self.counts=dict(SUCCESS=0,FAILURE=0,INVALID_INITIAL=0,NOT_RUN=384)
        durable_new(self.base/'FINAL.json',dict(context=self.context,worker=self.worker,launcher=self.launcher,
                    counts=self.counts,status='PAUSED_AT_EPISODE_BOUNDARY'))
        for name,child in [('WORKER_EXIT.json',self.worker),('JOB_EXIT.json',self.launcher)]:
            durable_new(self.base/name,dict(child=child,exit_code=0,stdout_closed=True))
    def check(self,base=None):return audit(base or self.base,self.contract,self.decision,self.context,self.worker,self.launcher)
    def test_pause_bundle_roundtrip_without_pixels_or_secrets(self):
        (self.base/'private').mkdir();(self.base/'private/access.json').write_text('{"test_secret":"excluded"}')
        parts=self.root/'parts';target=self.root/'returned';prepare(self.base,parts,self.context)
        evidence=materialize(parts,target,self.context)
        self.assertNotIn('private/access.json',evidence['files'])
        self.assertEqual(self.check(target)['completed'],0)
        self.assertFalse(allowed('work/evaluation/episodes/'+'a'*64+'/PIXELS.npz'))
        self.assertFalse(allowed('../FINAL.json'))
    def test_unknown_episode_refuses_release(self):
        self.ledger.open(self.ledger.next_unit()['id'])
        with self.assertRaises(ValueError):self.check()
    def test_qualification_open_without_provider_refuses_release(self):
        durable_new(self.base/'work/qualification/OPEN.json',{'fixture':'unknown'})
        with self.assertRaises((ValueError,FileNotFoundError)):self.check()
    def test_pid_reuse_refuses_release(self):
        value=read(self.base/'WORKER_EXIT.json');value['child']['start_ticks']=99
        import json
        (self.base/'WORKER_EXIT.json').write_text(json.dumps(value))
        with self.assertRaises(ValueError):self.check()

    def test_one_committed_failure_is_releasable_but_not_complete(self):
        import json
        unit=self.ledger.next_unit();self.ledger.open(unit['id']);d=self.ledger.directory(unit['id'])
        row=dict(unit,outcome='FAILURE',success=False)
        durable_new(d/'RESULT.json',row)
        for kind,name in [('OPEN','OPEN_PROVIDER.json'),('RESULT','PROVIDER.json')]:
            sha=file_sha(d/'OPEN.json') if kind=='OPEN' else 'b'*64
            n=(d/'OPEN.json').stat().st_size if kind=='OPEN' else 1024
            generation='eval384_'+digest([digest(self.contract),unit['id'],kind])
            durable_new(d/(kind+'_UPLOAD_INTENT.json'),dict(unit=unit,contract_sha256=digest(self.contract),generation=generation,sha256=sha,bytes=n))
            durable_new(d/name,dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',file_id=kind,generation=generation,sha256=sha,bytes=n))
        self.ledger.commit(unit['id'],'FAILURE',row,['RESULT.json','OPEN_PROVIDER.json','PROVIDER.json'])
        qdir=self.base/'work/qualification'
        durable_new(qdir/'RESULT.json',dict(status='FOUR_MODEL_NATIVE_PREFIX_PASS',contract_sha256=digest(self.contract),decision_sha256=digest(self.decision)))
        intent=dict(generation='eval384-qualification-'+digest([self.contract,self.decision]),sha256='d'*64,bytes=2048)
        durable_new(self.base/'work/QUALIFICATION_UPLOAD_INTENT.json',intent)
        durable_new(self.base/'work/QUALIFICATION_PROVIDER.json',dict(contract_sha256=digest(self.contract),decision_sha256=digest(self.decision),
            files={'RESULT.json':file_sha(qdir/'RESULT.json')},provider=dict(intent,tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',file_id='qualification')))
        final=read(self.base/'FINAL.json');final['counts'].update(FAILURE=1,NOT_RUN=383)
        (self.base/'FINAL.json').write_text(json.dumps(final))
        result=self.check();self.assertEqual(result['completed'],1);self.assertFalse(result['scientific_inference_ready'])
        with self.assertRaises(ValueError):audit(self.base,self.contract,{'different':'decision'},self.context,self.worker,self.launcher)
        final['counts'].update(FAILURE=2,NOT_RUN=382);(self.base/'FINAL.json').write_text(json.dumps(final))
        with self.assertRaises(ValueError):self.check()


if __name__=='__main__':unittest.main()
