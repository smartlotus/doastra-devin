"""CPU fixtures only: no real feature forward, gradient update or simulation."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import random
import unittest
from unittest.mock import patch
import numpy as np
import torch
from research import student636_points as core,student636_points_run as runner
from research.recovery_learning import training as old
from research.baseline_stability import training as checkpoint
from research.skill_recovery import common
from research.teacher_state_effect import branch


def pools():
    z=torch.arange(32*6*4,dtype=torch.float32).reshape(32,6,4)
    y=torch.arange(32*6*6*2,dtype=torch.float32).reshape(32,6,6,2)
    def extra(n,value):return dict(z=torch.full((n,4),value),labels=torch.full((n,6,2),value),
        masks=torch.ones((n,6,2)),reset_seeds=np.arange(n)%2)
    return z,y,extra(10,10.),extra(12,20.),extra(14,30.),extra(16,40.),extra(2,1000.)


def raw_input():
    pixels=np.arange(224*224*3,dtype=np.uint8).reshape(224,224,3)
    return dict(cam_top=np.stack([pixels,pixels]),cam_side=np.stack([pixels,pixels]),joint_state=np.zeros((2,5),np.float32))


class PointTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory(dir=runner.ROOT/'.runtime',prefix='test_student636_points_')
        self.run=Path(self.temp.name);self.now=[0.]
        self.ledger=runner.Ledger(self.run,'fixture',clock=lambda:self.now[0])
    def tearDown(self):self.temp.cleanup()

    def test_only_dense_eight_slots_change_and_old_streams_match(self):
        z,y,late,angular,coupled,recovery,points=pools()
        points['z'][1]+=100;points['labels'][1]+=100
        cfg=dict(feature_dim=4,train=dict(batch=64))
        a=core.PointSamplers(6101);b=old.FiveSamplers(6101,100000,200000,300000,400000)
        for _ in range(3):
            actual=core.compose(z,y,late,angular,coupled,recovery,points,a,cfg)
            baseline=old.compose(z,y,late,angular,coupled,recovery,b,cfg,'control')
            for value,reference in zip(actual,baseline):
                self.assertTrue(torch.equal(value[:184],reference[:184]))
                self.assertTrue(torch.equal(value[192:],reference[192:]))
            self.assertEqual(sum(float(v)==1000 for v in actual[0][184:192,0]),4)
            self.assertEqual(sum(float(v)==1100 for v in actual[0][184:192,0]),4)
            self.assertEqual({k:v for k,v in a.state.items() if k!='points'},b.state)

    def test_sham_is_exact_historical_control(self):
        args=pools();cfg=dict(feature_dim=4,train=dict(batch=64))
        a=core.PointSamplers(6102);b=old.FiveSamplers(6102,100000,200000,300000,400000)
        actual=core.compose(*args,a,cfg,enabled=False)
        expected=old.compose(*args[:-1],b,cfg,'control')
        for x,y in zip(actual,expected):self.assertTrue(torch.equal(x,y))
        self.assertEqual({k:v for k,v in a.state.items() if k!='points'},b.state)

    def test_rejects_unexecuted_point_lanes(self):
        args=list(pools());args[-1]['masks'][0,5]=0
        with self.assertRaisesRegex(ValueError,'executed'):
            core.compose(*args,core.PointSamplers(6101),dict(feature_dim=4,train=dict(batch=64)))

    def test_complete_six_stream_checkpoint_round_trip(self):
        class Holder:
            def __init__(self,v):self.value=v
            def state_dict(self):return deepcopy(self.value)
            def load_state_dict(self,v):self.value=deepcopy(v)
        head=Holder(dict(weight=torch.tensor([1.25])))
        opt=Holder(dict(state={0:dict(step=torch.tensor(3605.),exp_avg=torch.tensor([.5]))},param_groups=[]))
        rng=core.PointSamplers(6101)
        for name in rng.state:getattr(rng,name).integers(20,size=7)
        expected=deepcopy(rng.state);identity='fixture|candidate_6101'
        with patch.object(torch.cuda,'is_available',return_value=False):
            checkpoint.save_checkpoint(self.run,head,opt,5,rng,identity,self.ledger)
            saved,_=checkpoint.load_checkpoint(self.run)
            head.value['weight']*=0;opt.value['state'][0]['step']+=1
            for name in rng.state:getattr(rng,name).integers(20,size=4)
            self.assertEqual(checkpoint.restore(saved,head,opt,rng,identity,torch),5)
        self.assertEqual(rng.state,expected);self.assertEqual(float(head.value['weight'][0]),1.25)
        self.assertEqual(float(opt.value['state'][0]['step']),3605)
        damaged=deepcopy(expected);damaged.pop('points')
        with self.assertRaisesRegex(ValueError,'six-stream'):rng.state=damaged

    def test_cached_prediction_has_no_second_forward_and_rejects_input_change(self):
        raw=raw_input();native=np.arange(130,dtype=np.float64);calls=[]
        predict=lambda:(calls.append(1) or np.full((6,2),.2,np.float32))
        args=(dict(digest='fixture'),self.run,'control_6101','student636_6101','weight',636,raw,native,self.ledger,predict)
        key,value=runner.cached_prediction(*args)
        self.assertTrue(np.array_equal(value,.2*np.ones((6,2),np.float32)))
        runner.cached_prediction(*args);self.assertEqual(len(calls),1)
        self.assertEqual(self.ledger.state['student_windows'],1)
        changed=deepcopy(raw);changed['cam_top'][0,0,0,0]^=1
        with self.assertRaisesRegex(ValueError,'changed'):
            runner.cached_prediction(*args[:6],changed,native,self.ledger,predict)
        with self.assertRaisesRegex(ValueError,'changed'):
            runner.cached_prediction(*args[:7],native+1,self.ledger,predict)

    def test_stop_after_forward_preserves_cache_before_acknowledging(self):
        def predict():
            (self.run/'STOP').write_text('fixture');return np.ones((6,2),np.float32)
        args=(dict(digest='fixture'),self.run,'candidate_6101','student636_6102','weight',636,raw_input(),np.zeros(130),self.ledger,predict)
        with self.assertRaises(runner.Pause):runner.cached_prediction(*args)
        self.assertIsNone(self.ledger.state['pending_forward'])
        (self.run/'STOP').unlink()
        runner.cached_prediction(*args[:-1],lambda:self.fail('duplicate model forward'))
        self.assertEqual(self.ledger.state['student_windows'],1)

    def test_unknown_forward_is_not_repeated(self):
        args=(dict(digest='fixture'),self.run,'candidate_6101','student636_6101','weight',636,raw_input(),np.zeros(130),self.ledger)
        with self.assertRaisesRegex(ValueError,'float32'):
            runner.cached_prediction(*args,lambda:np.zeros((6,2),np.float64))
        self.assertEqual(self.ledger.state['student_windows'],1)
        with self.assertRaisesRegex(ValueError,'unknown'):
            runner.cached_prediction(*args,lambda:self.fail('unknown was resampled'))

    def test_resume_acknowledges_committed_forward_without_resampling(self):
        identity=dict(contract_digest='fixture');attempt=self.ledger.reserve_forward('features','point',identity)
        common.episode_unit(self.run,'features','point',row=dict(identity,attempt=attempt),arrays=dict(z=np.zeros(266,np.float32)))
        resumed=runner.Ledger(self.run,'fixture',clock=lambda:self.now[0]);resumed.finish_forward()
        self.assertEqual(resumed.state['feature_windows'],1);self.assertIsNone(resumed.state['pending_forward'])

    def test_caps_and_attempts_survive_restart(self):
        self.ledger.begin_unit('model|state');self.ledger.begin_unit('model|state')
        with self.assertRaises(runner.Exhausted):self.ledger.begin_unit('model|state')
        self.ledger.state['optimizer_attempts']['candidate_6101']=225
        with self.assertRaises(runner.Exhausted):self.ledger.reserve_update('candidate_6101')
        self.ledger.state['controls']=24000
        with self.assertRaises(runner.Exhausted):self.ledger.reserve_control()
        self.ledger.account();resumed=runner.Ledger(self.run,'fixture',clock=lambda:self.now[0])
        self.assertEqual(resumed.state['resets'],2);self.assertEqual(resumed.state['optimizer_attempts']['candidate_6101'],225)
        self.now[0]=1801
        with self.assertRaises(runner.Exhausted):resumed.tick()

    def test_native_cut_rejects_full_state_model_or_pixel_change(self):
        raw=raw_input();model=SimpleNamespace(body_pos=np.zeros((2,3)),body_quat=np.ones((2,4)))
        rng=np.random.default_rng(5);backend=SimpleNamespace(env=SimpleNamespace(model=model,np_random=rng))
        native=np.arange(130,dtype=np.float64)
        expected=(dict(native_rng_state=deepcopy(rng.bit_generator.state)),dict(native636=native.copy(),
            model_body_pos=model.body_pos.copy(),model_body_quat=model.body_quat.copy(),
            cam_top=raw['cam_top'].copy(),cam_side=raw['cam_side'].copy(),joint_window=raw['joint_state'].astype(float)))
        state=dict(id='student636_6101',cut_step=636)
        with patch.object(branch,'integration',return_value=native),patch('research.fte_followup.recovery_validation.physical_initial_state',return_value=('physical',{})):
            runner.admit_native(dict(digest='fixture'),self.run,state,backend,raw,expected)
            runner.admit_native(dict(digest='fixture'),self.run,state,backend,raw,expected)
            changed=deepcopy(raw);changed['cam_side'][0,0,0,0]^=1
            with self.assertRaisesRegex(ValueError,'pixels'):runner.admit_native(dict(digest='fixture'),self.run,state,backend,changed,expected)
            model.body_pos[0,0]=1
            with self.assertRaisesRegex(ValueError,'native/model'):runner.admit_native(dict(digest='fixture'),self.run,state,backend,raw,expected)
        model.body_pos[0,0]=0
        with patch.object(branch,'integration',return_value=native+1),patch('research.fte_followup.recovery_validation.physical_initial_state',return_value=('physical',{})):
            with self.assertRaisesRegex(ValueError,'native/model'):runner.admit_native(dict(digest='fixture'),self.run,state,backend,raw,expected)

    def test_draft_denied_before_inputs_or_run_creation(self):
        c=dict(schema='student636-point-correction-v1',caps=runner.CAPS,models=list(core.MODELS),
            total_new_semantic_updates=400,point_slots=[184,192],point_rng_offset=500000,
            semantic_updates_per_candidate=200,feature_dim=266,seeds=[6101,6102],
            mixture=dict(dense=184,old_late=96,angular=48,old_coupled=48,points=8),
            new_teacher_action_queries=0,new_reset_ids=0,automatic_downstream=False,
            status='DRAFT_NOT_AUTHORIZED',launch_authorized=False)
        c['digest']=runner.qualified.digest(c);path=self.run/'draft.json';common.write_json(path,c)
        target=self.run/'must_not_exist'
        with patch.object(runner,'material',side_effect=AssertionError('loaded resources')):
            with self.assertRaisesRegex(ValueError,'authorization required'):runner.execute(target,path)
        self.assertFalse(target.exists())

    def test_exact_run_binding_and_duplicate_manifest_refuse_before_worker(self):
        with patch.object(runner,'contract',return_value=dict(run='.runtime/different_fixture')):
            with self.assertRaisesRegex(ValueError,'exact frozen run'):runner.execute(self.run,'unused')
        c=dict(run=self.run.relative_to(runner.ROOT).as_posix(),digest='fixture')
        original=dict(task='kept');common.write_json(self.run/'MANIFEST.json',original)
        with patch.object(runner,'contract',return_value=c),patch.object(runner,'material',side_effect=AssertionError('worker started')):
            with self.assertRaises(FileExistsError):runner.execute(self.run,'unused')
        self.assertEqual(common.read_json(self.run/'MANIFEST.json'),original)
        self.assertFalse((self.run/'RESULT.json').exists())

    def test_feature_resume_does_not_construct_encoder(self):
        samples=[];stats=runner.bridge.ActionStats(common.read_json(runner.ROOT/'runs/fte_bridge_20261007/ACTION_STATS.json'))
        for i in (0,1):
            raw=raw_input();raw.update(pre_integration=np.arange(130,dtype=np.float64)+i,
                teacher_raw_chunk=np.full((16,2),.2+i*.01,np.float32))
            raw['proposed_h6']=raw['teacher_raw_chunk'][1:7].copy()
            path=self.run/f'query{i}.npz';common.atomic_npz(path,**raw)
            sample=dict(id=f'point{i}',source_query=path.relative_to(runner.ROOT).as_posix(),
                source_query_sha256=common.sha256_file(path),input_sha256=runner.arrays_digest({k:raw[k] for k in ('cam_top','cam_side','joint_state')}),
                native_sha256=runner.arrays_digest({'integration':raw['pre_integration']}),
                label_xy_m=raw['proposed_h6'].tolist(),label_normalized=stats.normalize(raw['proposed_h6']).tolist(),valid_lanes=6)
            samples.append(sample)
            identity=dict(contract_digest='fixture',source_query_sha256=sample['source_query_sha256'])
            attempt=self.ledger.reserve_forward('features',sample['id'],identity)
            common.episode_unit(self.run,'features',sample['id'],row=dict(identity,attempt=attempt,point_id=sample['id']),
                arrays=dict(z=np.zeros(266,np.float32),label=stats.normalize(raw['proposed_h6']),mask=np.ones((6,2),np.float32)))
            self.ledger.finish_forward()
        actual=runner.feature_cache(dict(digest='fixture'),dict(samples=samples),self.run,self.ledger,
            lambda run:self.fail('cached features constructed encoder'))
        self.assertEqual(actual['z'].shape,(2,266));self.assertEqual(self.ledger.state['feature_windows'],2)

    def test_development_gate_preserves_retention_and_requires_all_rows(self):
        rows=[dict(model=m,state_id=s,success=m.startswith('candidate_') or s=='retention870',valid=True)
            for m in core.MODELS for s in core.STATES]
        self.assertEqual(core.decide(rows)['reading'],'point_correction_development_signal')
        next(r for r in rows if r['model']=='candidate_6101' and r['state_id']=='retention870')['success']=False
        self.assertEqual(core.decide(rows)['reading'],'point_correction_gain_not_established')
        self.assertFalse(core.decide(rows)['generalization_established'])
        with self.assertRaisesRegex(ValueError,'12-unit'):core.decide(rows[:-1])

    def test_only_one_seed_has_paired_gain_is_not_reproduced_signal(self):
        rows=[dict(model=m,state_id=s,success=m!='control_6101' or s=='retention870',valid=True)
            for m in core.MODELS for s in core.STATES]
        self.assertEqual(core.decide(rows)['reading'],'point_correction_gain_not_established')


if __name__=='__main__':unittest.main()
