from copy import deepcopy
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from .readback import read_archive,audit_documents


class ReadbackTests(unittest.TestCase):
    def docs(self):
        initial={k:'a'*64 for k in ('model','optimizer','rng')}
        return {'SUPERVISOR_INTENT.json':{'seconds':180,'shutdown_grace':30,'automatic_replay':False},
            **{'result/'+name+'.json':dict(zip(('restore_attempts','update_attempts','probe_attempts'),counts))
               for name,counts in [('RESTORE_STARTED',(1,0,0)),('PROBE0_STARTED',(1,0,1)),
                                   ('UPDATE_STARTED',(1,1,1)),('PROBE1_STARTED',(1,1,2))]},
            'CHILD_EXIT.json':{'returncode':0,'timed_out':False,'forced_kill':False},
            'result/INTENT.json':{'scope':'B1_EXPOSURE_BACKEND_QUAL001','policy_construction_cap':1,
                'optimizer_update_cap':1,'anchor_prediction_cap':2,'native_calls':0,'automatic_replay':False},
            'result/INITIAL.json':initial,'result/TERMINAL.json':{
                'status':'GPU_BACKEND_QUALIFIED_NOT_SCREEN_RESULT','restore_attempts':1,'update_attempts':1,
                'probe_attempts':2,'restored':deepcopy(initial),'runtime':{'cuda':'12.8','versions':{
                'torch':'2.10.0+cu128','torchvision':'0.25.0+cu128','lerobot':'0.4.4'}}},
            'result/UPDATE_RETURNED.json':{'loss':.5},
            **{'result/'+k+'.json':{'anchor':{'frame':0},'prediction':[0.]*4,'target':[1.]*4} for k in ('PROBE0','PROBE1')}}
    def test_scope_restoration_and_target_are_required(self):
        docs=self.docs();self.assertFalse(audit_documents(docs,{'frame':0},[1.]*4)['formal_screen_executed'])
        for key,value in [('probe_attempts',3),('status','FAILED_NO_REPLAY'),('restored',{})]:
            altered=deepcopy(docs);altered['result/TERMINAL.json'][key]=value
            with self.assertRaises(ValueError):audit_documents(altered,{'frame':0},[1.]*4)
        with self.assertRaises(ValueError):audit_documents(docs,{'frame':0},[0.]*4)
    def test_hash_correct_but_unsafe_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'result.tar'
            with tarfile.open(p,'w') as t:
                m=tarfile.TarInfo('../escape.json');m.size=2;t.addfile(m,io.BytesIO(b'{}'))
            receipt={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size,'members':{}}
            with self.assertRaises(ValueError):read_archive(p,receipt)

    def test_inconsistent_start_receipts_and_budget_are_rejected(self):
        for name in ('RESTORE_STARTED','PROBE0_STARTED','UPDATE_STARTED','PROBE1_STARTED'):
            docs=self.docs();docs['result/'+name+'.json']={}
            with self.assertRaises(ValueError):audit_documents(docs,{'frame':0},[1.]*4)
        docs=self.docs();docs['SUPERVISOR_INTENT.json']['seconds']=360
        with self.assertRaises(ValueError):audit_documents(docs,{'frame':0},[1.]*4)


if __name__=='__main__':unittest.main()
