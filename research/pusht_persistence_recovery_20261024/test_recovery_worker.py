"""Production runner control flow with simulated compute/provider, real immutable local files."""
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from research.pusht_formal_act_20261024.portable_unit import manifest as disk
from . import recovery_worker,fresh_qualification


class WorkerTests(unittest.TestCase):
    def setUp(self):
        directory=Path(__file__).resolve().parents[2]/'.runtime/persistence_worker_tests';directory.mkdir(parents=True,exist_ok=True)
        temp=tempfile.TemporaryDirectory(dir=directory);self.addCleanup(temp.cleanup)
        self.base=Path(temp.name).resolve();self.root=self.base/'packet';self.root.mkdir()
        self.run_dir=self.base/'runs/96_7102';self.run_dir.mkdir(parents=True)
        self.checkpoint=self.run_dir/'imported_checkpoint/original.COMMITTED.json'
        self.q=self.base/'runs/qualification/QUALIFICATION.json'
        self.platform={'fixture':True};self.updates=0;self.saved=[];self.stop_after_first=False;self.fail_publish=False
        disk.atomic(self.root/'manifest.json',{})
        self.meta=dict(identity='original',manifest_sha256=disk.sha(self.root/'manifest.json'),
            item=dict(id='96_7102',dose=96,seed=7102),training_contract_id='contract',data_manifest_sha256='data',mode_family='formal')
        disk.atomic(self.run_dir/'RUN.json',self.meta)
        disk.atomic(self.run_dir/'PERSISTENCE_FAILURE_IMPORT.json',dict(identity='original',step=2750,
            status='FAILURE_CONTAINER_CAPSULE_IMPORTED_NOT_MODEL_RESTORED',synthetic_pause_written=False,checkpoint=str(self.checkpoint)))
        disk.atomic(self.q,dict(status='PASS',deployment_identity='deployment',platform=self.platform,
            actual_optimizer_updates=3,formal_optimizer_updates=0,zero_receipt='zero',reference_receipt='reference',replay_receipt='replay'))
        self.modules={}
        def module(name,**attrs):
            value=types.ModuleType(name);value.__dict__.update(attrs);self.modules[name]=value;return value
        package=module('portable_unit',__file__=str(self.root/'portable_unit/__init__.py'),__path__=[])
        m=dict(status='BUDGET_FROZEN',assets=[],budget={},experiment={'updates_per_model':5000})
        module('portable_unit.manifest',read=disk.read,sha=disk.sha,atomic=disk.atomic,verify=lambda root:m)
        module('portable_unit.train_worker',construct=lambda *a:(None,)*5,deployment_identity=lambda m:'deployment')
        module('portable_unit.formal_identity',contract=lambda *a:dict(contract_id='contract',data_manifest_sha256='data'),model_identity=lambda *a:'original')
        module('portable_unit.dataset_adapter',validate_selection=lambda *a:None,check_stats=lambda *a:None)
        module('portable_unit.environment',qualify_environment=lambda *a:self.platform,budget_check=lambda *a:None)
        module('portable_unit.recipe',validate_model_recipe=lambda *a:dict(model_count=4))
        module('portable_unit.runtime_policy',require_no_user_cap=lambda *a:None,provider_identity=lambda:'fresh',provider_deadline_seconds=lambda:None)
        receipt=dict(step=2750,platform=self.platform,elapsed=1,initial_tensor_identity='initial')
        def commit(local,dest,meta,parent):
            path=dest/(str(meta['step'])+'_'+str(len(self.saved))+'.COMMITTED.json');disk.atomic(path,meta);return path
        module('portable_unit.checkpoint_store',validate=lambda *a:(receipt,self.base/'fake.pt'),commit=commit,capacity_check=lambda *a:dict(reserve_bytes=100))
        class Uncertain(RuntimeError):pass
        outer=self
        class Publisher:
            @classmethod
            def from_manifest(cls,*args):return cls()
            def verify_checkpoint(self,*args):pass
            def checkpoint(self,path,run):
                if outer.fail_publish:raise Uncertain('fixture')
                outer.saved.append(disk.read(path)['step'])
                if outer.stop_after_first:(outer.run_dir/'STOP').touch()
                return path.with_suffix('.PROVIDER.json')
            def offload_cache(self,*args):pass
        module('portable_unit.provider_persistence',Publisher=Publisher,PersistenceUncertain=Uncertain,provider_receipt_path=lambda p:p)
        package.state=module('portable_unit.state',restore=lambda *args:2750,payload=lambda step,*args:dict(step=step),save=lambda p,value:p.write_bytes(b'fixture'))
        def update(*args):self.updates+=1;return {'loss':0}
        package.vendor_act=module('portable_unit.vendor_act',update=update)
        package.access_boundary=module('portable_unit.access_boundary',from_manifest=lambda *a:types.SimpleNamespace(base=self.base),update=lambda boundary,fn,*a:fn(*a),ScopedStop=type('ScopedStop',(Exception,),{}))
        module('torch',load=lambda *a,**k:dict(step=2750,sampled_windows=44000,precision='fp32',scaler=None))

    def execute(self):
        self.checkpoint.parent.mkdir(parents=True,exist_ok=True)
        self.checkpoint.write_text('{"fixture":true}')
        (self.base/'fake.pt').write_bytes(b'fixture tensor')
        proof=disk.read(self.run_dir/'PERSISTENCE_FAILURE_IMPORT.json')
        proof.update(original_provider_receipt_created=False,original_publication='UNKNOWN',
            original_checkpoint_sha256=disk.sha(self.base/'fake.pt'),original_metadata_sha256={
            'RUN.json':disk.sha(self.run_dir/'RUN.json'),'FINAL_COMMITTED.json':disk.sha(self.checkpoint)})
        (self.run_dir/'PERSISTENCE_FAILURE_IMPORT.json').write_text(json.dumps(proof))
        original=Path.read_text
        def read_text(path,*a,**k):
            if str(path).replace('\\','/')=='/proc/sys/kernel/random/boot_id':return 'fixture-boot'
            return original(path,*a,**k)
        with patch.dict(sys.modules,self.modules),patch.dict(os.environ,DOASTRA_EXCHANGE_BASE=str(self.base),DOASTRA_QUALIFICATION_BASE=str(self.base)),patch.object(Path,'read_text',read_text),patch.object(fresh_qualification,'verify_fresh',return_value={'fixture':True}):
            recovery_worker.run(self.root,self.run_dir,self.q,self.checkpoint,disk.sha(self.run_dir/'PERSISTENCE_FAILURE_IMPORT.json'))

    def test_remaining_updates_end_at_original5000_and_first_save2751(self):
        self.execute()
        self.assertEqual(self.updates,2250);self.assertEqual(self.saved[0],2751);self.assertEqual(self.saved[-1],5000)
        self.assertEqual(disk.read(self.run_dir/'TERMINAL.json')['new_optimizer_updates'],2250)
        self.assertFalse((self.run_dir/'OWNER.json').exists())

    def test_stop_after_first_save_closes_without_another_update(self):
        self.stop_after_first=True;self.execute()
        self.assertEqual(self.updates,1);self.assertEqual(disk.read(self.run_dir/'STATUS.json')['event'],'PAUSED')
        self.assertTrue((self.run_dir/'FIRST_RECOVERED_UPDATE_PROVIDER_VERIFIED.json').exists())

    def test_unknown_publication_is_not_retried_or_marked_first_update_durable(self):
        self.fail_publish=True
        with self.assertRaises(RuntimeError):self.execute()
        self.assertEqual(self.updates,1);self.assertEqual(disk.read(self.run_dir/'STATUS.json')['event'],'PERSISTENCE_UNKNOWN')
        self.assertFalse((self.run_dir/'FIRST_RECOVERED_UPDATE_PROVIDER_VERIFIED.json').exists())
