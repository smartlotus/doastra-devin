from pathlib import Path
from types import SimpleNamespace
import copy
import numpy as np
import pytest
from research.followup_suite import config,mechanism,cube,control,resources
from research.skill_recovery import common,cycle_control


def rows(success_count):
    return [{'reset_seed':i,'success':i<success_count,'valid':True} for i in range(20)]


def test_axis_gate_requires_consistent_supported_direction_at_both_seeds():
    result=config.axis_gate({6101:{'all_x':rows(17),'all_y':rows(3)},6102:{'all_x':rows(16),'all_y':rows(4)}})
    assert result['method_admitted'] and result['sensitive_axis']=='y'
    tied=config.axis_gate({6101:{'all_x':rows(10),'all_y':rows(10)},6102:{'all_x':rows(10),'all_y':rows(10)}})
    assert not tied['method_admitted'] and tied['sensitive_axis'] is None
    conflict=config.axis_gate({6101:{'all_x':rows(17),'all_y':rows(3)},6102:{'all_x':rows(3),'all_y':rows(17)}})
    assert not conflict['method_admitted']


def test_phase_membership_uses_pre_action_contact_history():
    assert mechanism.phase_enabled('pre_contact',contact=False,had_contact=False,dxy=.2,near=.04)
    assert not mechanism.phase_enabled('pre_contact',contact=False,had_contact=True,dxy=.2,near=.04)
    assert not mechanism.phase_enabled('pre_contact',contact=True,dxy=.2,near=.04)
    assert mechanism.phase_enabled('contact',contact=True,dxy=.2,near=.04)
    assert mechanism.phase_enabled('near_target',contact=False,dxy=.02,near=.04)


def test_loss_weights_preserve_mean_scale_and_native_jaw_ratio():
    weights=config.normalized_weights('x',4,2)
    assert np.mean(weights)==pytest.approx(1.) and weights[0]/weights[1]==pytest.approx(2.)
    assert weights[1]==weights[2]==weights[3]
    assert np.mean(config.normalized_weights('y',2,2))==pytest.approx(1.)
    with pytest.raises(ValueError):config.normalized_weights('z',4)


def test_native_baseline_gate_is_per_seed_and_does_not_select_best():
    cfg={'suite':config.recipe()}
    result={'summary':{'uniform_889501':{'successes':4},'uniform_889502':{'successes':4}}}
    assert cube.baseline_admitted(cfg,result)
    result['summary']['uniform_889502']['successes']=3
    assert not cube.baseline_admitted(cfg,result)


def test_native_snapshot_import_is_private_and_path_bound(tmp_path):
    for folder in ('first','second'):
        src=tmp_path/folder/'src/manipulation_lab';src.mkdir(parents=True)
        (src/'__init__.py').write_text('',encoding='utf-8')
        (src/'specs.py').write_text('class TaskSpec: pass\n',encoding='utf-8')
        (src/'env.py').write_text('from .specs import TaskSpec\nclass CubeEnv: pass\n',encoding='utf-8')
        (src/'expert.py').write_text('class ScriptedExpert: pass\n',encoding='utf-8')
    first=cube.native_modules({'cube_snapshot':str(tmp_path/'first')})
    second=cube.native_modules({'cube_snapshot':str(tmp_path/'second')})
    assert first[0].__name__!=second[0].__name__
    assert 'followup_cube_native_' in first[0].__name__
    assert Path(second[0].__file__).is_relative_to(tmp_path/'second')


def test_native_windows_repeat_first_frame_and_exclude_short_terminal_labels(tmp_path):
    cache=tmp_path/'cache';cache.mkdir();items={}
    for seed,split in [(1,'train'),(2,'validation')]:
        path=cache/f'episode_{seed}.npz'
        features=np.tile(np.arange(14,dtype='float32')[:,None],(1,1024))
        vectors=np.tile(np.arange(14,dtype='float32')[:,None],(1,16))
        actions=np.tile(np.arange(13,dtype='float32')[:,None],(1,4))
        common.atomic_npz(path,features=features,vectors=vectors,actions=actions)
        items[str(seed)]={'file':str(path),'sha256':common.sha256_file(path),'split':split}
    common.write_json(cache/'RESULT.json',{'episodes':items,'state_mean':[0]*16,'state_std':[1]*16})
    pools,_=cube.pools(tmp_path);z,y=pools['train']
    assert z.shape==(2,2080) and y.shape==(2,6,4)
    assert not z[0].any()
    assert np.all(z[1,:1024]==5) and np.all(z[1,1024:2048]==6)
    np.testing.assert_array_equal(y[1,:,0],np.arange(6,12))


class FakeEnv:
    render_enabled=False
    spec=SimpleNamespace(max_steps=6,max_delta=.008,cube_half_size=.012)
    goal_body=0
    model=SimpleNamespace(body_pos=np.asarray([[.24,.065,.001]]))
    def reset(self,seed):
        self.step_count=0;self.target=np.asarray([.2,0,.08]);self.tracker=SimpleNamespace(success=False,lifted=False)
        self.data=SimpleNamespace(qpos=np.zeros(7),qvel=np.zeros(7),act=np.zeros(0),ctrl=np.zeros(6));return {}
    def truth(self):return SimpleNamespace(object_pose=(.24,0,.012),ee_pose=(.2,0,.08))
    def step(self,command):self.target=self.target+command[:3]*self.spec.max_delta;self.step_count+=1;return {},0,False,False,{}


def test_native_persistent_block_preserves_jaw_and_matched_rms(tmp_path,monkeypatch):
    monkeypatch.setattr(cube,'progress',lambda *a,**k:None)
    expert=SimpleNamespace(phase='approach',action=lambda truth,target:np.array([0.,0.,0.,-1.]))
    budget=SimpleNamespace(tick=lambda:None)
    row,arrays=cube.episode(FakeEnv(),expert,11,budget,tmp_path,'test',expert=True,
                            structure='persistent',spec={'perturb_rms_m':.002})
    assert arrays['action'].shape==(6,4) and np.all(arrays['action'][:,3]==-1.)
    np.testing.assert_allclose(arrays['actual_noise_xyz'],np.tile(arrays['actual_noise_xyz'][0],(6,1)))
    assert row['actual_vector_rms_mm']==pytest.approx(2.,rel=1e-6)
    assert len(row['initial_state_sha256'])==64


def test_native_saturation_prevents_false_mechanism_confirmation():
    cfg={'suite':config.recipe()}
    r={'rows':{'x':[dict(a,actual_vector_rms_mm=.5) for a in rows(17)],
               'y':[dict(a,actual_vector_rms_mm=2.) for a in rows(3)]}}
    decision=cube.native_mechanism(cfg,r,'y')
    assert decision['inferred_axis']=='y' and not decision['dose_comparable'] and not decision['mechanism_replicated']


def test_completed_external_g1_is_skipped_without_process(tmp_path,monkeypatch):
    parent=tmp_path/'parent';parent.mkdir();target=tmp_path/'g1';target.mkdir()
    common.write_json(parent/'PIPELINE_STATE.json',{'phase':'all','stages':{}})
    common.write_json(target/'RESULT.json',{'status':'COMPLETE'})
    common.write_json(target/'PIPELINE_STATE.json',{'status':'COMPLETE','stages':{}})
    monkeypatch.setattr(control.subprocess,'Popen',lambda *a,**k:pytest.fail('must not spawn a finished G1'))
    assert control.stage_process({},parent,'G1','external',target,'test',external=True)
    record=common.read_json(parent/'PIPELINE_STATE.json')['stages']['G1']
    assert record['reused_without_worker']


def test_stage_process_keeps_partial_pause_and_blocks_downstream(tmp_path,monkeypatch):
    parent=tmp_path/'parent';parent.mkdir();target=parent/'partial'
    common.write_json(parent/'PIPELINE_STATE.json',{'phase':'g2','stages':{}})
    class Child:
        pid=123;returncode=0
        def __init__(self,*a,**k):common.write_json(target/'PAUSE_REQUEST.json',{'safe_boundary':'episode'})
        def poll(self):return 0
    monkeypatch.setattr(control.subprocess,'Popen',Child)
    assert not control.stage_process({},parent,'partial','g2_eval',target,'test',seed=6101)
    assert common.read_json(parent/'PIPELINE_STATE.json')['status']=='PAUSED'


def test_upstream_binding_rejects_changed_result(tmp_path):
    path=tmp_path/'result.json';common.write_json(path,{'status':'COMPLETE','value':1})
    config.bind_upstream(tmp_path/'child',[path])
    common.write_json(path,{'status':'COMPLETE','value':2})
    with pytest.raises(ValueError,match='evidence drift'):config.bind_upstream(tmp_path/'child',[path])


def test_stage_targets_reject_wrong_run_seed_and_arm(tmp_path,monkeypatch):
    registered={name:tmp_path/name for name in config.RUNS}
    monkeypatch.setattr(config,'RUNS',registered)
    assert control.stage_target(registered['g3_weighting'],'g3_train',6101,'uniform')==registered['g3_weighting']/'uniform_6101'
    with pytest.raises(ValueError):control.stage_target(registered['g3_weighting'],'g3_train',123,'uniform')
    with pytest.raises(ValueError):control.stage_target(registered['g2_mechanism'],'g4_collect',None,None)
    with pytest.raises(ValueError):control.stage_target(registered['g4_cube_transfer'],'g4_train',889501,'extra-budget-arm')


def test_resource_pause_keeps_other_owner_and_leaves_receipt(tmp_path,monkeypatch):
    monkeypatch.setattr(resources,'ROOT',tmp_path)
    monkeypatch.setattr(resources,'lab_busy',lambda:True)
    (tmp_path/'STOP').write_text('isolated parent pause')
    run=tmp_path/'child'
    from research.p1_closeout.runtime import Paused
    with pytest.raises(Paused):resources.wait_for_lab(run)
    assert (run/'PAUSE_REQUEST.json').is_file()


def test_native_confirmation_requires_both_fixed_seeds():
    cfg={'suite':config.recipe()};result={'rows':{}}
    for seed in cfg['suite']['g4']['seeds']:
        result['rows'][f'uniform_{seed}']=rows(3);result['rows'][f'weighted_{seed}']=rows(17)
    decision=cube.compare(cfg,result,confirmation=True)
    assert decision['supported_at_two_fixed_seeds'] and decision['confirmation']
    result['rows']['weighted_889502']=rows(3)
    assert not cube.compare(cfg,result)['supported_at_two_fixed_seeds']


def test_native_serving_uses_exact_training_stats_and_endpoint(tmp_path):
    from research.p1_closeout.contract import digest
    cfg={'suite':config.recipe()};root=tmp_path/'root';run=tmp_path/'trained';run.mkdir()
    common.write_json(root/'cache/RESULT.json',{'status':'COMPLETE','state_mean':[0]})
    identity={'extra':{'cache_sha':common.sha256_file(root/'cache/RESULT.json')}}
    common.write_json(run/'P1_IDENTITY.json',identity)
    common.write_json(run/'CHECKPOINT.json',{'current':{'sha256':'endpoint'}})
    common.write_json(run/'RESULT.json',{'checkpoint_sha256':'endpoint'})
    saved={'step':3000,'identity':digest(identity)}
    cube.verify_training_context(cfg,root,run,saved)
    common.write_json(root/'cache/RESULT.json',{'status':'COMPLETE','state_mean':[1]})
    with pytest.raises(ValueError,match='statistics drift'):cube.verify_training_context(cfg,root,run,saved)


def test_weighted_training_is_not_paid_when_mechanism_gate_misses(tmp_path,monkeypatch):
    from research.followup_suite import weighting
    monkeypatch.setattr(config,'RUNS',{'g2_mechanism':tmp_path/'g2'})
    monkeypatch.setattr(weighting,'RUNS',{'g2_mechanism':tmp_path/'g2'})
    common.write_json(tmp_path/'g2/RESULT.json',{'status':'COMPLETE','gate':{'method_admitted':False}})
    assert weighting.admission({'suite':config.recipe()},tmp_path/'g3') is None
    result=common.read_json(tmp_path/'g3/RESULT.json')
    assert result['status']=='CONDITION_NOT_MET' and not result['training_executed']


def test_native_checkpoint_resume_matches_continuous_training(tmp_path,monkeypatch):
    import torch
    torch.set_num_threads(1);monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(common,'runtime_source_identity',lambda:{'isolated_cpu_fixture':'unchanged'})
    cfg={'digest':'isolated-test','runtime_sources':{'test':'fixed'},'suite':config.recipe()}
    spec=cfg['suite']['g4'];spec.update(updates=2,effective_batch=8,microbatch=4,head_lr=.001)
    z=np.random.default_rng(3).normal(size=(12,16)).astype('float32');y=np.zeros((12,6,4),dtype='float32')
    root=tmp_path/'root';(root/'cache').mkdir(parents=True);common.write_json(root/'cache/RESULT.json',{'status':'COMPLETE'})
    monkeypatch.setattr(cube,'pools',lambda _:({'train':(z,y),'validation':(z,y)}, {'state_mean':[0]*16,'state_std':[1]*16,'task_spec':{'max_delta':.008}}))
    monkeypatch.setattr(cube,'head',lambda:torch.nn.Linear(16,24))
    a=tmp_path/'a';a.mkdir();b=tmp_path/'b';b.mkdir()
    with common.worker_session(a,stage='isolated CPU numerical check'):cube.train(cfg,root,a,889501,device='cpu')
    original=cube.Budget
    class PauseBudget(original):
        def __init__(self,*args):super().__init__(*args);self.calls=0
        def tick(self):
            self.calls+=1
            if self.calls==2:cycle_control.request_pause(self.run,note='isolated CPU pause')
            return super().tick()
    monkeypatch.setattr(cube,'Budget',PauseBudget)
    with common.worker_session(b,stage='isolated CPU pause check'):assert cube.train(cfg,root,b,889501,device='cpu') is None
    monkeypatch.setattr(cube,'Budget',original);cycle_control.resume(b,note='isolated CPU resume')
    with common.worker_session(b,stage='isolated CPU continuation check'):cube.train(cfg,root,b,889501,device='cpu')
    first=cube.load_checkpoint(a/'CHECKPOINT.json');second=cube.load_checkpoint(b/'CHECKPOINT.json')
    assert first['step']==second['step']==2
    assert all(torch.equal(value,second['model'][key]) for key,value in first['model'].items())
