"""Regression checks for versioned audit repairs; no native/model construction."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np

from research.p3a_integration_r1 import io, campaign, terminal
from research.p3a_integration_r1.transactions import CallLedger, PendingUnknown, read_history
from research.p3a_integration_r1.counters import reconcile, TX_KEYS, DIRECT_KEYS
from research.p3a_data_scale.config import NATIVE_CAPS
from research.matched_labeler.packet import canonical, load as load_packet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'extensions/manipulation_lab/src'))


def freeze(folder, *, kind='CPU_ONLY_PRODUCTION_CALLGRAPH_FIXTURE', **options):
    run = Path(folder).resolve()
    c = dict(schema=campaign.SCHEMA, kind=kind, run=str(run), start_wall=time.time(),
        inherited_preparation_s=0, stage_caps_s=dict(original_preparation=0,preparation=60,collection=120,training=120,evaluation=120,audit=120),
        total_s=240, max_worker_sessions=4, collection_native_caps=dict(NATIVE_CAPS), collection_per_unit_trial_controls=25000,
        per_unit_sweeps=25, per_unit_live_cap=1000,
        collection_units=[dict(ordinal=i,key=str(r),root=r,condition=['home','target_x_p030'][i],delta=[[0.,0.],[.03,0.]][i]) for i,r in enumerate([-901,-902])],
        storage=dict(new_cap_bytes=64*1024**2,raw_cap_bytes=32*1024**2,free_floor_bytes=0,ledger_max_bytes=1024**2),
        source_sha256={str(p.resolve()):io.sha(p) for p in (ROOT/'research/p3a_integration_r1').glob('*.py')})
    c.update(options)
    c['digest'] = hashlib.sha256(canonical(c).encode()).hexdigest()
    path=run/'CONTRACT.json'
    path.write_text(json.dumps(c),encoding='utf8')
    return c,path


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime',prefix='audit_r1_')
        self.run=Path(self.tmp.name)
        self.limits=dict(new_cap_bytes=64*1024**2,raw_cap_bytes=32*1024**2,free_floor_bytes=0,ledger_max_bytes=1024**2)
        self.store=io.bind(self.run,self.limits)

    def tearDown(self):
        self.tmp.cleanup()

    def test_packet_roundtrip_and_no_hot_tree_scan(self):
        from research.p3a_integration_r1.packet import dump
        data=dict(x=np.arange(100,dtype=np.float64),s='test')
        with patch.object(Path,'rglob',side_effect=AssertionError('hot-path scan')):
            dump(self.run/'collection/frame',data)
            for _ in range(20):self.store.capacity(100,100)
        got,_=load_packet(self.run/'collection/frame')
        np.testing.assert_array_equal(data['x'],got['x'])
        self.assertEqual(self.store.raw_used,sum(p.stat().st_size for p in (self.run/'collection').rglob('*') if p.is_file()))
        self.store.reconcile()

    def test_raw_total_and_free_floor_fail_before_write(self):
        target=self.run/'collection/raw.json'
        self.store.limits['raw_cap_bytes']=1
        with self.assertRaises(io.CapacityError):self.store.write(target,{'x':1})
        self.assertFalse(target.exists())
        self.store.limits['raw_cap_bytes']=10**6
        self.store.limits['new_cap_bytes']=1
        with self.assertRaises(io.CapacityError):self.store.write(target,{'x':1})
        self.store.limits['new_cap_bytes']=10**6
        with patch.object(io.shutil,'disk_usage',return_value=type('Disk',(),{'free':0})()):
            with self.assertRaises(io.CapacityError):self.store.write(target,{'x':1})
        self.assertFalse(target.exists())

    def test_atomic_overflow_retains_charged_temp_and_old_generation(self):
        path=self.run/'checkpoint'
        self.store.write(path,{'generation':1})
        before=path.read_bytes()
        with self.assertRaises(io.CapacityError):
            with self.store.atomic(path,3,replace=True) as f:f.write(b'oversized')
        self.assertEqual(path.read_bytes(),before)
        self.assertTrue(any(p.suffix=='.tmp' for p in self.store.sizes))
        self.store.reconcile()
        with self.assertRaises(ValueError):self.store.remove(path,expected_sha256='bad')
        self.store.remove(path,expected_sha256=io.sha(path))
        self.store.reconcile()

    def test_nested_atomic_writes_share_the_same_reservation(self):
        self.store.limits['new_cap_bytes']=100
        with self.store.atomic(self.run/'outer',80) as f:
            f.write(b'x'*50)
            with self.assertRaises(io.CapacityError):self.store.write(self.run/'inner',{'value':'y'*30})
        self.assertFalse(self.store.holds)
        self.assertEqual(self.store.used,50)

    def test_runtime_preflight_failure_releases_owner(self):
        c,contract=freeze(self.run)
        c['kind']='MATCHED_SUPPORT_DATA_SCALE'
        with patch.object(campaign,'load',return_value=c),patch('spatial.runtime.check_runtime',side_effect=RuntimeError('dependency unavailable')):
            with self.assertRaisesRegex(RuntimeError,'dependency unavailable'):campaign.execute(contract,self.run)
        self.assertFalse((self.run/'owner.json').exists())

    def test_inventory_rejects_second_writer_and_path_escape(self):
        (self.run/'alien').write_bytes(b'bad')
        with self.assertRaises(RuntimeError):self.store.reconcile()
        with self.assertRaises(ValueError):self.store.write(self.run.parent/'escape',{})

    def test_incremental_native_api_and_exclusive_writer(self):
        tx=CallLedger(self.run/'collection/native_transactions',dict(controls=300),'unit')
        try:
            with self.assertRaises(FileExistsError):CallLedger(tx.folder,dict(controls=300),'other')
            queries=[];tx.db.set_trace_callback(queries.append)
            with patch.object(Path,'rglob',side_effect=AssertionError('hot scan')):
                for i in range(100):
                    ident=tx.reserve(dict(controls=1),str(i));tx.confirm_call('controls');tx.commit(ident)
            self.assertEqual(tx.state['charged'],dict(controls=100))
            self.assertFalse(any('SELECT' in q.upper() and 'FROM TX' in q.upper() for q in queries))
        finally:tx.close()
        summary,rows=read_history(self.run/'collection/native_transactions')
        self.assertEqual(len(rows),100);self.assertEqual(summary['charged'],summary['confirmed'])
        self.store.reconcile()

    def test_unknown_cannot_refund_replay_or_resume(self):
        folder=self.run/'native';tx=CallLedger(folder,dict(controls=2),'x')
        ident=tx.reserve(dict(controls=2),'interrupted');tx.confirm_call('controls')
        tx.commit(ident,complete=False)
        with self.assertRaises(PendingUnknown):tx.reserve(dict(controls=1),'replay')
        tx.close();other=CallLedger(folder,dict(controls=2),'y')
        try:
            self.assertTrue(other.failed)
            self.assertEqual(other.state['charged']['controls'],2)
            with self.assertRaises(PendingUnknown):other.reserve(dict(controls=1),'replay')
        finally:other.close()

    def test_real_process_crash_leaves_durable_unknown_no_replay(self):
        script="""import sys,time
from pathlib import Path
from research.p3a_integration_r1 import io
from research.p3a_integration_r1.transactions import CallLedger
run=Path(sys.argv[1]);store=io.bind(run,dict(new_cap_bytes=67108864,raw_cap_bytes=33554432,free_floor_bytes=0,ledger_max_bytes=1048576))
tx=CallLedger(run/'native',dict(controls=1),'crash-fixture')
tx.reserve(dict(controls=1),'action');store.write(run/'READY.json',dict(status='DURABLE_RESERVATION'))
time.sleep(60)
"""
        child=subprocess.Popen([sys.executable,'-B','-c',script,str(self.run)],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            until=time.monotonic()+15
            while not (self.run/'READY.json').exists() and child.poll() is None and time.monotonic()<until:time.sleep(.05)
            self.assertTrue((self.run/'READY.json').exists())
            child.kill();child.wait(timeout=5)
            summary,rows=read_history(self.run/'native')
            self.assertEqual(summary['charged']['controls'],1);self.assertEqual(summary['confirmed']['controls'],0)
            self.assertIsNotNone(summary['pending'])
            with self.assertRaises(FileExistsError):CallLedger(self.run/'native',dict(controls=1),'replay')
        finally:
            if child.poll() is None:child.kill();child.wait()

    def test_failed_sql_commit_preserves_durable_unknown_reservation(self):
        folder=self.run/'native';tx=CallLedger(folder,dict(controls=1),'x')
        ident=tx.reserve(dict(controls=1),'action');tx.confirm_call('controls')
        tx.db.execute("CREATE TRIGGER fail_commit BEFORE UPDATE ON tx BEGIN SELECT RAISE(ABORT,'injected'); END")
        with self.assertRaises(Exception):tx.commit(ident)
        tx.close()
        s,rows=read_history(folder)
        self.assertEqual(s['charged']['controls'],1);self.assertEqual(s['confirmed']['controls'],0)
        self.assertIsNotNone(s['pending']);self.assertEqual(rows[0]['status'],'RESERVED_UNCONFIRMED')

    def test_all_22_native_fields_reject_individual_drift(self):
        caps=dict(NATIVE_CAPS);used={k:0 for k in caps}
        summary=dict(schema='p3a-call-ledger-r1',caps=caps,pending=None,failed=False,next_transaction_id=1,last_committed_transaction_id=0,charged=dict(used),confirmed=dict(used))
        self.assertEqual(len(TX_KEYS|DIRECT_KEYS),22)
        reconcile(used,summary,[],[],caps)
        for key in caps:
            with self.subTest(key=key):
                changed=dict(used);changed[key]=1
                with self.assertRaises(ValueError):reconcile(changed,summary,[],[],caps)
        for bad in ({},dict(used,alien=0),dict(used,live_controls=True)):
            with self.assertRaises(ValueError):reconcile(bad,summary,[],[],caps)
        with self.assertRaises(ValueError):reconcile(used,summary,[],[dict(key='candidate_restores',count=0)],caps)

    def test_real_cpu_collection_audit_and_supervisor_receipt(self):
        from research.p3a_integration_r1.entry import supervise
        c,contract=freeze(self.run)
        result=supervise(contract,self.run)
        self.assertEqual(result['status'],'COMPLETE',terminal.read(self.run/'ERROR.json') if (self.run/'ERROR.json').exists() else result)
        self.assertTrue(terminal.completion(self.run,c))
        self.assertFalse((self.run/'owner.json').exists())
        audit=terminal.read(self.run/'COLLECTION_AUDIT.json')
        self.assertEqual(audit['attempts'],2);self.assertEqual(audit['qualified'],2)
        from types import SimpleNamespace
        from research.p3a_integration_r1 import audit as saved_audit
        state=terminal.read(self.run/'BUDGET.json')
        snapshot={str(p):io.sha(p) for p in self.run.rglob('*') if p.is_file()}
        inputs=saved_audit.Inputs(SimpleNamespace(run=self.run,s=state,c=c,phase='audit'))
        with patch.object(io,'write',side_effect=AssertionError('audit must be pure')):
            self.assertEqual(saved_audit.audit_collection(c,inputs),audit)
        self.assertEqual(snapshot,{str(p):io.sha(p) for p in self.run.rglob('*') if p.is_file()})
        before={p.name:io.sha(p) for p in self.run.iterdir() if p.is_file()}
        with self.assertRaises(RuntimeError):supervise(contract,self.run,resume=True)
        self.assertEqual(before,{p.name:io.sha(p) for p in self.run.iterdir() if p.is_file()})

    def test_clean_pause_exact_resume_keeps_session_and_budget(self):
        from research.p3a_integration_r1.ledger import Paused
        from research.p3a_integration_r1.entry import supervise
        c,contract=freeze(self.run)
        def pause(c,b):
            b.s['cursor']=None
            b.store.write(b.run/'STOP',dict(scope=str(b.run)))
            b.require_clean_pause()
        self.assertEqual(campaign.execute(contract,self.run,task=pause),'PAUSED')
        spent=terminal.read(self.run/'BUDGET.json')['spent_s']['preparation']
        result=supervise(contract,self.run,resume=True)
        self.assertEqual(result['status'],'COMPLETE',result)
        state=terminal.read(self.run/'BUDGET.json')
        self.assertEqual(state['sessions'],2);self.assertGreaterEqual(state['spent_s']['preparation'],spent)
        self.assertTrue(terminal.completion(self.run,c))

    def test_public_cli_process_pause_resume_does_not_replay_committed_root(self):
        c,contract=freeze(self.run,fixture_pause_once=True)
        args=[sys.executable,'-B','-m','research.p3a_integration_r1.entry']
        for action,expected in [('start','PAUSED'),('resume','COMPLETE')]:
            answer=subprocess.run(args+[action,'--run',str(self.run),'--contract',str(contract)],cwd=ROOT,capture_output=True,text=True,timeout=90)
            self.assertEqual(answer.returncode,0,answer.stderr)
            self.assertEqual(json.loads(answer.stdout)['status'],expected,answer.stdout)
        state=terminal.read(self.run/'BUDGET.json')
        self.assertEqual(state['sessions'],2)
        self.assertEqual([r['root'] for r in state['collection_rows']],[-901,-902])
        summary,rows=read_history(self.run/'collection/native_transactions')
        self.assertEqual(len(rows),summary['last_committed_transaction_id'])
        self.assertTrue(terminal.completion(self.run,c))

    def test_full_cpu_capsule_restores_optimizer_rng_sampler_exactly(self):
        import torch
        from research.p3a_integration_r1 import capsules
        from research.p3a_data_scale.data import Sampler,select_nested
        from research.state_robust_visual_control_20261018 import recovery_runtime as rt
        candidates=[dict(key=str(i),root=i,condition=['home','target_x_p030'][i%2],label_qualified=True,steps=5) for i in range(64)]
        rows,_=select_nested(candidates);stream=Sampler(rows,7101)
        torch.manual_seed(91);model=torch.nn.Linear(2,2);opt=torch.optim.AdamW(model.parameters(),lr=.001);sched=torch.optim.lr_scheduler.StepLR(opt,1,.9)
        def step():
            picks=stream.draw(4);x=torch.tensor([[float(e),float(t)] for e,t in picks]);opt.zero_grad();loss=model(x).square().mean();loss.backward();opt.step();sched.step();return float(loss.detach())
        with patch.object(torch.cuda,'is_available',return_value=False):
            step();path=self.run/'capsule.pt';record=capsules.save_checkpoint(self.store,path,rt.payload(1,model,opt,sched,stream,'fixture','fixture'),1024**2)
            loss=step();identity=rt.fingerprint(rt.payload(2,model,opt,sched,stream,'fixture','fixture'))
            rt.restore(path,model,opt,sched,stream,record['sha256'],1)
            self.assertEqual(step(),loss);self.assertEqual(rt.fingerprint(rt.payload(2,model,opt,sched,stream,'fixture','fixture')),identity)
        self.store.reconcile()

    def test_final_tick_failure_cannot_create_completion(self):
        from research.p3a_integration_r1.ledger import StageClosed
        c,contract=freeze(self.run)
        def task(c,b):
            b.s['spent_s'][b.phase]=c['stage_caps_s'][b.phase]
            return dict(artifacts_sha256={})
        with self.assertRaises(StageClosed):campaign.execute(contract,self.run,task=task)
        self.assertEqual(terminal.read(self.run/'BUDGET.json')['status'],'INCOMPLETE')
        self.assertFalse((self.run/'RESULT.json').exists());self.assertFalse((self.run/'COMPLETE_RECEIPT.json').exists())

    def test_receipt_empty_bad_hash_active_owner_and_half_commit_rejected(self):
        from research.p3a_integration_r1.entry import supervise
        c,contract=freeze(self.run);self.assertEqual(supervise(contract,self.run)['status'],'COMPLETE')
        path=self.run/'COMPLETE_RECEIPT.json';original=path.read_bytes()
        for value in ({},[],dict(schema='p3a-completion-r1',contract_digest=c['digest'],files={})):
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):terminal.completion(self.run,c)
        path.write_bytes(original)
        (self.run/'owner.json').write_text('{}')
        with self.assertRaises(ValueError):terminal.completion(self.run,c)
        (self.run/'owner.json').unlink()
        budget=self.run/'BUDGET.json';saved=budget.read_bytes();value=json.loads(saved);value['status']='FINALIZING';budget.write_text(json.dumps(value))
        with self.assertRaises(ValueError):terminal.completion(self.run,c)
        budget.write_bytes(saved)
        (self.run/'COLLECTION_AUDIT.json').write_text('{}')
        with self.assertRaises(ValueError):terminal.completion(self.run,c)

    def test_failure_before_receipt_never_validates(self):
        from research.p3a_integration_r1.entry import supervise
        c,contract=freeze(self.run)
        original=io.Store.write
        def fail(store,path,value,**kw):
            if Path(path).name=='COMPLETE_RECEIPT.json':raise OSError('receipt disk failure')
            return original(store,path,value,**kw)
        with patch.object(io.Store,'write',fail):
            with self.assertRaises(OSError):supervise(contract,self.run)
        self.assertEqual(terminal.read(self.run/'BUDGET.json')['status'],'COMPLETE')
        with self.assertRaises(FileNotFoundError):terminal.completion(self.run,c)
        from research.p3a_integration_r1.entry import status
        self.assertEqual(status(self.run,c)['status'],'FINALIZATION_UNVERIFIED')

    def test_named_action_rejection_does_not_hide_internal_value_error(self):
        from manipulation_lab.env_action_r1 import CubeEnv,ActionRejected
        from manipulation_lab.specs import TaskSpec
        env=CubeEnv.__new__(CubeEnv);env.np=np;env._ready=True;env.step_count=0;env.spec=TaskSpec()
        env.tracker=type('Tracker',(),dict(success=False))();env.target=np.array([.22,0,.09])
        with self.assertRaises(ActionRejected):env.step([2,0,0,0])
        def internal(_):raise ValueError('broken numerical configuration')
        env.solve_ik=internal
        with self.assertRaisesRegex(ValueError,'broken numerical configuration'):env.step([0,0,0,0])
        tree=ast.parse((ROOT/'extensions/manipulation_lab/branch1_corrective_r1.py').read_text(encoding='utf8'))
        step_handlers=[h for n in ast.walk(tree) if isinstance(n,ast.Try) and any(isinstance(a,ast.Call) and isinstance(a.func,ast.Attribute) and a.func.attr=='step' for a in ast.walk(ast.Module(body=n.body,type_ignores=[]))) for h in n.handlers if isinstance(h.type,ast.Name)]
        self.assertTrue(any(h.type.id=='ActionRejected' for h in step_handlers))

    def test_pure_stage_reducer_requires_lift_then_simultaneous_stable_task(self):
        from manipulation_lab.c3_stage_reducer_r1 import reduce_stages
        from manipulation_lab.specs import TaskSpec
        n=8;obj=np.tile([.24,0,.012],(n,1));ee=np.tile([.1,0,.1],(n,1));goal=obj.copy()
        trace=dict(object_pose=obj,goal_pose=goal,ee_pose=ee,linear_speed=np.zeros(n),angular_speed=np.zeros(n),fixed_contact=np.zeros(n,bool),moving_contact=np.zeros(n,bool),table_contact=np.ones(n,bool),jaw_open=np.ones(n,bool))
        first=reduce_stages(trace,TaskSpec());self.assertTrue(first['ever_observed']['stable_at_released_goal']);self.assertFalse(first['ordered_task']['success'])
        obj[1,2]=.05;trace['fixed_contact'][1]=trace['moving_contact'][1]=True;trace['jaw_open'][1]=False;trace['table_contact'][1]=False
        got=reduce_stages(trace,TaskSpec())
        self.assertEqual(got['ordered_task']['first_lift_control'],1);self.assertEqual(got['ordered_task']['first_success_control'],6)
        trace['linear_speed'][4]=1
        self.assertFalse(reduce_stages(trace,TaskSpec())['ordered_task']['success'])


if __name__=='__main__':unittest.main(verbosity=2)
