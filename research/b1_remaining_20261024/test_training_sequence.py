from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch,Mock
from .training_sequence import dispatch,train_next
from research.pusht_formal_act_20261024.portable_unit.manifest import read,atomic,sha,digest

ROOT=Path(__file__).resolve().parents[2]


class DispatchTests(unittest.TestCase):
    def setUp(self):
        check=patch("research.b1_remaining_20261024.completed_prefix.scoped_order",return_value=[dict(id="dose120_seed886101",dose=120,seed=886101)])
        check.start();self.addCleanup(check.stop)
        tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name);self.package=self.base/'package';module=self.package/'cubeplace_unit';module.mkdir(parents=True)
        (module/'__init__.py').write_text('')
        self.worker=module/'worker.py';self.run=self.base/'runs/fixture'

    def script(self,event,exitcode):
        self.worker.write_text("import sys,json,time\nfrom pathlib import Path\nrun=Path(sys.argv[sys.argv.index('--run')+1]);run.mkdir(parents=True,exist_ok=True)\ntime.sleep(.2)\n(run/'STATUS.json').write_text(json.dumps({'event':"+repr(event)+"}))\nsys.exit("+str(exitcode)+")\n")

    def test_actual_child_exit_identity_and_no_double_dispatch(self):
        self.script('QUALIFICATION_STAGE1_SAVED',0)
        owner=dispatch(self.base,sys.executable,self.package,self.run,'qualify-start')
        folder=self.base/'children/fixture_qualify-start';proof=read(folder/'EXIT.json')
        self.assertEqual(proof['child'],owner);self.assertEqual(proof['exit_code'],0);self.assertTrue(proof['stdout_closed'])
        self.assertEqual(read(folder/'OWNER.json'),owner)
        with self.assertRaises(FileExistsError):dispatch(self.base,sys.executable,self.package,self.run,'qualify-start')

    def test_failed_child_retains_exit_and_never_reports_completion(self):
        self.script('FAILED',7)
        with self.assertRaises(RuntimeError):dispatch(self.base,sys.executable,self.package,self.run,'qualify-start')
        proof=read(self.base/'children/fixture_qualify-start/EXIT.json')
        self.assertEqual(proof['exit_code'],7);self.assertTrue(proof['stdout_closed'])

    def test_unresolved_exchange_is_not_clean_completion(self):
        self.script('PAUSED_EXCHANGE_UNRESOLVED',0)
        with self.assertRaises(ValueError):dispatch(self.base,sys.executable,self.package,self.run,'qualify-start')

    def test_wrong_qualification_accounting_never_dispatches_formal_model(self):
        data=self.package/'data.json';atomic(data,{'experiment':{'campaign_id':'formal'}})
        outer=dict(schema='doastra.round2.portable.v1',cubeplace_contract='data.json',
            qualification={'run_name':'qualification'},execution_scope={'allowed_model_ids':['dose120_seed886101']},
            assets=[dict(relative_path='data.json',sha256=sha(data),size_bytes=data.stat().st_size)])
        outer['contract_id']=digest(outer);atomic(self.package/'manifest.json',outer)
        calls=[]
        def child(base,python,package,run,mode,**kwargs):
            calls.append(mode);run.mkdir(parents=True,exist_ok=True)
            if mode=='qualify-start':
                atomic(run/'QUALIFICATION_STAGE1.json',{'split_receipt':'fixture'})
                return {'pid':1,'boot_id':'fixture'}
            atomic(run/'QUALIFICATION.json',dict(status='PASS',actual_optimizer_updates=4,formal_optimizer_updates=0,
                first_process={'pid':1,'boot_id':'fixture'},restored_process={'pid':2,'boot_id':'fixture'}))
            return {'pid':2,'boot_id':'fixture'}
        with patch('research.b1_remaining_20261024.training_sequence.dispatch',side_effect=child), \
             patch('research.b1_remaining_20261024.training_sequence.create',return_value=(None,Mock())), \
             patch('research.b1_remaining_20261024.training_sequence.prepare_child') as prepare:
            with self.assertRaises(ValueError):train_next(self.base,sys.executable,self.package)
        self.assertEqual(calls,['qualify-start','qualify-resume'])

    def test_full_sequence_binds_original_provider_proof_and_leaves_student_pending(self):
        from research.pusht_formal_act_20261024.portable_unit.checkpoint_store import commit
        from research.b1_formal30_20261024.persistence import Checkpoints,TIER
        data=self.package/'data.json';atomic(data,{'experiment':{'campaign_id':'formal'}})
        namespace=self.package/'namespace.json';atomic(namespace,{'line':'b1','parent_id':'fixture-parent'})
        outer=dict(schema='doastra.round2.portable.v1',cubeplace_contract='data.json',qualification={'run_name':'qualification'},
            execution_scope={'allowed_model_ids':['dose120_seed886101']},runtime={'b1_provider':{'namespace_path':'namespace.json'}},
            assets=[dict(relative_path=p.name,sha256=sha(p),size_bytes=p.stat().st_size) for p in [data,namespace]])
        outer['contract_id']=digest(outer);atomic(self.package/'manifest.json',outer)
        calls=[]
        def child(base,python,package,run,mode,**kwargs):
            calls.append(mode);run.mkdir(parents=True,exist_ok=True)
            if mode=='qualify-start':
                atomic(run/'QUALIFICATION_STAGE1.json',{'split_receipt':'fixture'});return {'pid':1,'boot_id':'fixture'}
            if mode=='qualify-resume':
                atomic(run/'QUALIFICATION.json',dict(status='PASS',actual_optimizer_updates=3,formal_optimizer_updates=0,
                    first_process={'pid':1,'boot_id':'fixture'},restored_process={'pid':2,'boot_id':'fixture'}))
                return {'pid':2,'boot_id':'fixture'}
            self.assertEqual(kwargs['model'],'dose120_seed886101')
            metadata=dict(outer_contract='fixture',cubeplace_contract='fixture',platform={},formal=True)
            atomic(run/'RUN.json',metadata);obj=run/'fixture.pt';obj.write_bytes(b'synthetic full state')
            folder=run/'models/dose120_seed886101';receipt=commit(obj,folder/'checkpoints',dict(identity='fixture',step=10000,platform={}))
            store=Mock();store.private=run/'private';store.put.side_effect=lambda p,line,generation,digest,size:dict(
                file_id='fixture-id',line=line,generation=generation,sha256=digest,bytes=size,tier=TIER,parent_id='fixture-parent')
            Checkpoints(store,read(namespace),None,dict(identity='fixture',run=metadata)).publish(receipt,run/'RUN.json')
            atomic(folder/'RESULT.json',dict(status='COMPLETE_FIXED_FINAL',step=10000,sampled_windows=40000,checkpoint=str(receipt),identity='fixture'))
            return {'pid':3,'boot_id':'fixture'}
        with patch('research.b1_remaining_20261024.training_sequence.dispatch',side_effect=child), \
             patch('research.b1_remaining_20261024.training_sequence.create',return_value=(None,Mock())), \
             patch('research.b1_remaining_20261024.training_sequence.prepare_child') as prepare:
            result=train_next(self.base,sys.executable,self.package)
        self.assertEqual(calls,['qualify-start','qualify-resume','train']);self.assertEqual(prepare.call_count,3)
        self.assertFalse(result['release_eligible']);self.assertEqual(result['development_episodes'],0)
        self.assertEqual(result['provider']['file_id'],'fixture-id')
