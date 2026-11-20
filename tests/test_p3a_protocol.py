"""CPU-only protocol/finite-budget and exact sampler capsule tests.

The small linear model is a test fixture, never an ACT qualification claim.
"""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from research.p3a_data_scale.config import STAGE_CAPS,NATIVE_CAPS
from research.p3a_data_scale.data import Sampler,select_nested
from research.p3a_data_scale.ledger import Ledger,StageClosed,Paused
from research.p3a_data_scale.analysis import analyse
from research.p3a_data_scale.collection import CollectionBudget


def contract():
    return dict(digest='fixture',start_wall=__import__('time').time(),inherited_preparation_s=747.237882,
        stage_caps_s=copy.deepcopy(STAGE_CAPS),total_s=25200,collection_native_caps=dict(NATIVE_CAPS),collection_per_unit_trial_controls=25000,
        storage=dict(new_cap_bytes=10**8,raw_cap_bytes=10**7,free_floor_bytes=0))


def evaluation_rows(c,success=lambda root,seed,cell,size:size==48):
    return [dict(root=r,seed=s,condition=cell,source_id='NEW'+str(size),valid=True,initial_success=False,
        initial_fingerprint=str(r)+cell,success=success(r,s,cell,size)) for r in c['dev_roots'] for s in (7101,7102) for cell in ('home','target_x_p030') for size in (24,48)]


class ProtocolTests(unittest.TestCase):
    def test_mock_whole_chain_automatically_advances_and_binds_final_costs(self):
        from contextlib import ExitStack,nullcontext
        from types import SimpleNamespace
        import hashlib,json
        from research.p3a_data_scale import worker
        events=[]
        with tempfile.TemporaryDirectory(dir=Path.cwd()/'.runtime') as tmp:
            root=Path(tmp);run=root/'run';c=contract();c.update(max_worker_sessions=4,collection_units=[],model_order=[])
            c['storage']['start_free_bytes']=0
            def collect(c,b):events.append('collect');return []
            def ac(c,b):events.append('audit_collection')
            def selection(rows):events.append('selection');return dict(stats={})
            def train(c,b,s):events.append('train');b.s['completed_models']={str(i):{} for i in range(4)};b.persist()
            def evaluate(c,b,s):
                events.append('evaluate');(run/'EVALUATION_RESULT.json').write_text('{}',encoding='utf8')
            def ae(c,b):events.append('audit_evaluation');return dict(status='FIXTURE_ONLY_NOT_SCIENCE')
            with ExitStack() as stack:
                for name,value in [('ROOT',root),('RUN',run),('load_contract',lambda:c)]:stack.enter_context(patch.object(worker,name,value))
                stack.enter_context(patch('research.p3a_data_scale.ledger.ROOT',root))
                stack.enter_context(patch('spatial.runtime.check_runtime',lambda:None))
                stack.enter_context(patch('spatial.runtime.ProjectLock',lambda path:nullcontext()))
                stack.enter_context(patch('research.q1_sync.admission.check_admission',lambda:dict(status='FIXTURE')))
                stack.enter_context(patch('psutil.virtual_memory',lambda:SimpleNamespace(available=3*1024**3)))
                stack.enter_context(patch('research.deployment_efficiency.g05_train.admit_or_wait',lambda n:dict(admission='capacity_available',telemetry=dict(free_memory_bytes=7000*1024**2))))
                for target,value in [('collection.collect',collect),('audit.audit_collection',ac),('training.build_selection',selection),('training.train',train),('evaluation.evaluate',evaluate),('audit.audit_evaluation',ae)]:
                    stack.enter_context(patch('research.p3a_data_scale.'+target,value))
                worker.execute()
            self.assertEqual(events,['collect','audit_collection','selection','train','evaluate','audit_evaluation'])
            result=json.loads((run/'RESULT.json').read_text(encoding='utf8'))
            self.assertEqual(result['status'],'COMPLETE');self.assertFalse(result['long_term_goal_achieved'])
            self.assertEqual(result['budget_sha256'],hashlib.sha256((run/'BUDGET.json').read_bytes()).hexdigest())
            self.assertEqual(result['cleanup_sha256'],hashlib.sha256((run/'FINAL_CLEANUP.json').read_bytes()).hexdigest())
            self.assertFalse((run/'owner.json').exists())

    def test_raw_frame_anchor_alignment_and_terminal_exclusion(self):
        from research.p3a_data_scale.data import Dataset
        from research.matched_labeler.packet import dump
        with tempfile.TemporaryDirectory(dir=Path.cwd()/'.runtime') as tmp:
            folder=Path(tmp);states=[dict(joint_state=np.full(5,i,np.float32)) for i in range(3)]
            dump(folder/'unit_0_trajectory',dict(states=states,actions=np.array([[.2,.1],[.3,.1]],np.float32)))
            for i in range(3):
                value=dict(pixels={cam:np.full((224,224,3),10*(i+1),np.uint8) for cam in ('cam_top','cam_side')})
                dump(folder/('unit_0_initial' if i==0 else 'steps/unit_0_'+str(i).zfill(4)),value)
            stats=dict(images=dict(mean=[0]*3,std=[1]*3),state=dict(mean=[0]*5,std=[1]*5),action=dict(mean=[0]*2,std=[1]*2))
            ds=Dataset([dict(run=tmp,stem='unit_0',steps=2)],stats);batch=ds.batch_numpy([(0,0),(0,1)])
            self.assertAlmostEqual(float(batch['observation.images.cam_top'][0,0,0,0]),10/255,places=6)
            self.assertAlmostEqual(float(batch['observation.images.cam_top'][1,0,0,0]),20/255,places=6)
            np.testing.assert_array_equal(batch['action'][1,0],[np.float32(.3),np.float32(.1)])
            self.assertEqual(int(batch['action_is_pad'][1].sum()),15)
            with self.assertRaises(ValueError):ds.batch_numpy([(0,2)])

    def test_shared_server_normalizes_once_and_serves_own_first_six_lanes(self):
        import torch
        from research.state_robust_visual_control_20261018 import recovery_runtime as rt
        from research.state_robust_visual_control_20261018.recovery_evaluation import validate_action_receipts,validate_predictions
        class Policy:
            def eval(self):pass
            def predict_action_chunk(self,batch):
                self.batch=batch
                return torch.arange(32,dtype=torch.float32).reshape(1,16,2)/100
        model=Policy();stats=dict(images=dict(mean=[.485,.456,.406],std=[.229,.224,.225]),state=dict(mean=[1]*5,std=[2]*5),action=dict(mean=[.2,.1],std=[.1,.2]))
        obs={cam:np.full((224,224,3),90,np.uint8) for cam in ('cam_top','cam_side')}
        obs.update({name:3. for name in ('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll')})
        server=rt.Server(model,stats,'FULL',device='cpu');chunk=server.chunk([obs])
        np.testing.assert_array_equal(model.batch['observation.state'].numpy(),np.ones((1,5),np.float32))
        prediction=np.arange(32,dtype=np.float32).reshape(16,2)/100
        validate_predictions([prediction],[chunk],stats)
        arrays=dict(action_xy=chunk.copy(),replan_steps=np.array([0]),dxy=np.array([.1]*6+[.01]),yaw_error_deg=np.zeros(7))
        validate_action_receipts(dict(steps=6,success=True),arrays,[chunk])
        arrays['action_xy'][0,0]+=.01
        with self.assertRaises(ValueError):validate_action_receipts(dict(steps=6,success=True),arrays,[chunk])

    def test_budget_preserves_exact_old_cost_and_does_not_borrow_stage(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()/'.runtime') as tmp:
            b=Ledger(contract(),run=Path(tmp))
            self.assertEqual(b.s['spent_s']['original_preparation'],747.237882)
            b.enter('collection');b.s['spent_s']['collection']=4800
            with self.assertRaises(StageClosed):b.tick()
            self.assertEqual(b.s['spent_s']['training'],0)

    def test_only_exact_clean_pause_resumes_never_pending_unknown(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()/'.runtime') as tmp:
            c=contract();b=Ledger(c,run=Path(tmp));b.s['status']='PAUSED';b.persist()
            other=Ledger(c,resume=True,run=Path(tmp));self.assertEqual(other.s['sessions'],0)
            other.reserve('uncommitted-native-attempt');other.s['status']='PAUSED';other.persist()
            with self.assertRaises(RuntimeError):Ledger(c,resume=True,run=Path(tmp))

    def test_scope_stop_pauses_clean_boundary_without_touching_other_run(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()/'.runtime') as tmp:
            b=Ledger(contract(),run=Path(tmp));(Path(tmp)/'STOP').write_text('fixture')
            with self.assertRaises(Paused):b.require_clean_pause()
            self.assertEqual(b.s['status'],'PAUSED');self.assertIsNone(b.s['pending'])

    def test_trial_cap_is_checked_before_native_calls(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()/'.runtime') as tmp:
            b=Ledger(contract(),run=Path(tmp));native=CollectionBudget(Path(tmp)/'collection',b.c,b)
            try:
                native.begin_unit('fixture');native.unit_trial=24999
                with self.assertRaises(StageClosed):native.begin_trial('fixture',2)
                self.assertIsNone(native.tx.state['pending']);self.assertEqual(native.used['trial_controls'],0)
            finally:native.close()

    def test_native_pending_is_not_replayed_on_resume(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()/'.runtime') as tmp:
            c=contract();b=Ledger(c,run=Path(tmp));folder=Path(tmp)/'collection';native=CollectionBudget(folder,c,b)
            native.begin_unit('fixture');native.begin_trial('fixture',2);native.close()
            with self.assertRaises(RuntimeError):CollectionBudget(folder,c,b)

    def test_raw_bound_is_checked_before_packet_write(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()/'.runtime') as tmp:
            c=contract();c['storage']['raw_cap_bytes']=100;b=Ledger(c,run=Path(tmp));folder=Path(tmp)/'collection';native=CollectionBudget(folder,c,b)
            try:
                with self.assertRaises(StageClosed):native.dump(folder/'forbidden',dict(array=np.arange(100)))
                self.assertFalse((folder/'forbidden.npz').exists())
            finally:native.close()

    def test_paired_cluster_gate_and_denominator(self):
        c=dict(dev_roots=list(range(12)),statistics=dict(bootstrap_seed=20102061,bootstrap_repeats=10000))
        rows=evaluation_rows(c);result=analyse(rows,c)
        self.assertEqual(result['status'],'QUALIFIED_DEVELOPMENT_DATA_SCALE_GAIN')
        self.assertEqual(result['independent_root_clusters'],12);self.assertFalse(result['independent_confirmation'])
        with self.assertRaises(ValueError):analyse(rows[:-1],c)
        rows[0]['initial_fingerprint']='bad'
        with self.assertRaises(ValueError):analyse(rows,c)

    def test_point_pass_with_interval_crossing_zero_is_uncertain(self):
        c=dict(dev_roots=list(range(12)),statistics=dict(bootstrap_seed=20102061,bootstrap_repeats=10000))
        def outcome(r,s,cell,size):
            if cell=='home':return True
            return (r<3 if size==48 else 3<=r<4)
        result=analyse(evaluation_rows(c,outcome),c)
        self.assertTrue(result['point_gate_pass']);self.assertEqual(result['status'],'DEVELOPMENT_DIRECTION_UNCERTAIN')

    def test_full_cpu_fixture_capsule_restores_new_sampler_and_all_state(self):
        import torch
        from research.state_robust_visual_control_20261018 import recovery_runtime as rt
        attempts=[dict(key=str(i),root=i,condition=['home','target_x_p030'][i%2],label_qualified=True,steps=5) for i in range(64)]
        rows,_=select_nested(attempts);stream=Sampler(rows,7101)
        torch.manual_seed(91);model=torch.nn.Linear(2,2);opt=torch.optim.AdamW(model.parameters(),lr=.001);sched=torch.optim.lr_scheduler.StepLR(opt,1,.9)
        def step():
            chosen=stream.draw(4);x=torch.tensor([[float(e),float(t)] for e,t in chosen]);opt.zero_grad();loss=model(x).square().mean();loss.backward();opt.step();sched.step();return float(loss.detach())
        with tempfile.TemporaryDirectory(dir=Path.cwd()/'.runtime') as tmp:
            step();cp=Path(tmp)/'state.pt';record=rt.save_checkpoint(cp,rt.payload(1,model,opt,sched,stream,'fixture','fixture'))
            expected_loss=step();expected=rt.fingerprint(rt.payload(2,model,opt,sched,stream,'fixture','fixture'))
            rt.restore(cp,model,opt,sched,stream,record['sha256'],1)
            self.assertEqual(step(),expected_loss);self.assertEqual(rt.fingerprint(rt.payload(2,model,opt,sched,stream,'fixture','fixture')),expected)

    def test_inference_export_readback_fingerprint_rejects_tensor_drift(self):
        import torch
        from research import short01_act_model_20261017 as act
        with tempfile.TemporaryDirectory(dir=Path.cwd()/'.runtime') as tmp:
            model=torch.nn.Linear(2,2).float();path=Path(tmp)/'inference.pt'
            payload=dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},step=5000,key='fixture',contract_digest='fixture',stats={})
            torch.save(payload,path)
            decoded=torch.load(path,map_location='cpu',weights_only=False)
            self.assertEqual(act.tensor_digest(decoded['model']),act.tensor_digest(model.state_dict()))
            decoded['model']['weight'][0,0]+=1
            self.assertNotEqual(act.tensor_digest(decoded['model']),act.tensor_digest(model.state_dict()))


if __name__=='__main__':unittest.main()
