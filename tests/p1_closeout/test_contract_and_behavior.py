import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from research.p1_closeout import contract, data, evaluation, long_term, pipeline, training, monitor, runtime
from research.skill_recovery import common


def test_fte_window_alignment_and_train_statistics():
    cfg=contract.read(contract.PLAN/'CONTRACT.json')
    ds=data.Windows(cfg)
    cache,_=long_term.bridge.load_cache(contract.FTE_RUNS[0])
    expected={}
    for name in ('train','validation'):
        got=[]
        for episode,anchor in ds.pools[name]:
            got.append(ds.arrays[episode]['action_xy'][anchor:anchor+6])
        # Cache episode ordering differs, compare stable keys and every label.
        manifest=contract.read(contract.FTE_RUNS[0]/'FEATURES_MANIFEST.json')
        targets={}
        for episode,entry in manifest['episodes'].items():
            if entry.get('file') and entry['split']==name:
                with np.load(contract.FTE_RUNS[0]/entry['file']) as blob:
                    for anchor,label in zip(blob['anchors'],blob['labels']):targets[(episode,int(anchor))]=label
        assert set(ds.pools[name])==set(targets)
        for key,label in zip(ds.pools[name],got):np.testing.assert_array_equal(label,targets[key])
        assert all(len(label)==6 for label in got)
    assert not set(e['episode_id'] for e in ds.split['train']) & set(e['episode_id'] for e in ds.split['validation'])
    first=ds.pools['train'][0];arrays=ds.arrays[first[0]]
    frames=long_term.bridge.window_observation(arrays,0)
    np.testing.assert_array_equal(frames[0]['cam_top'],frames[1]['cam_top'])


def test_hold_is_fixed_absolute_mocap_target():
    backend=SimpleNamespace(env=SimpleNamespace(data=SimpleNamespace(mocap_pos=np.array([[.23,-.04,.08]])),mocap_id=0))
    hold=evaluation.Hold(backend)
    a=hold.chunk([{},{}]);backend.env.data.mocap_pos[0,:2]=[.3,.1]
    np.testing.assert_allclose(hold.chunk([{},{}]),a)
    np.testing.assert_allclose(a,np.tile([.23,-.04],(6,1)))


@pytest.mark.parametrize('structure',['iid','x','y','persistent'])
def test_equal_vector_rms(structure):
    noise=long_term.perturbations(structure,np.random.default_rng(7),.002)
    assert np.sqrt(np.square(noise).sum(-1).mean())==pytest.approx(.002,rel=1e-6)
    if structure=='x':assert not noise[:,1].any()
    if structure=='y':assert not noise[:,0].any()
    if structure=='persistent':np.testing.assert_array_equal(noise,np.tile(noise[0],(6,1)))


def test_recipe_stage_counts_and_p1_before_long_term():
    cfg=contract.recipe();items=pipeline.stages(cfg,Path('run'))
    assert sum(c=='train' for _,c,_,_ in items)==4
    assert sum(c=='evaluate' for _,c,_,_ in items)==9
    assert sum(c=='cost' for _,c,_,_ in items)==8
    assert [c for _,c,_,_ in items].index('paper') < [c for _,c,_,_ in items].index('generative')
    assert all(c not in ('generative','mechanism') for _,c,_,_ in pipeline.stages(cfg,Path('run'),False))


def test_missing_or_duplicate_not_counted_as_policy_failure():
    row={'valid':True,'success':False,'reset_seed':1,'stage':'approach'}
    with pytest.raises(ValueError):evaluation.summarize([])
    with pytest.raises(ValueError):evaluation.summarize([row,row])
    with pytest.raises(ValueError):evaluation.summarize([dict(row,valid=False)])
    assert evaluation.summarize([row])['successes']==0
    lo,hi=evaluation.wilson(20,40)
    assert .35<lo<.36 and .64<hi<.65


@pytest.mark.parametrize('keys',[[b'\xe0',b'P'],[b'\x00',b';'],[b'f'],[b'r'],[b'p']])
def test_monitor_keys_never_control(keys):
    it=iter(keys);assert not monitor.key_is_quit(lambda:next(it))
    with pytest.raises(StopIteration):next(it)


def test_full_checkpoint_resume_and_corruption_fallback(tmp_path):
    import torch
    torch.manual_seed(123);net=torch.nn.Linear(3,2);opt=torch.optim.AdamW(net.parameters(),lr=.01)
    rng=np.random.default_rng(43);stub=SimpleNamespace(state_min=np.zeros(5),state_span=np.ones(5))
    def step(model,optimizer,generator):
        x=torch.tensor(generator.normal(size=(4,3)),dtype=torch.float32)
        optimizer.zero_grad();loss=model(x).square().mean();loss.backward();optimizer.step()
    step(net,opt,rng);pointer=training.save_checkpoint(tmp_path,net,opt,1,rng,stub,'id')
    saved=training.load_checkpoint(pointer)
    step(net,opt,rng);expected=copy.deepcopy(net.state_dict())
    recovered=torch.nn.Linear(3,2);other=torch.optim.AdamW(recovered.parameters(),lr=.01)
    recovered.load_state_dict(saved['model']);other.load_state_dict(saved['optimizer'])
    replay=np.random.default_rng();replay.bit_generator.state=saved['sampler_rng']
    step(recovered,other,replay)
    for key,value in expected.items():assert torch.equal(value,recovered.state_dict()[key])
    training.save_checkpoint(tmp_path,recovered,other,2,replay,stub,'id')
    pointer_data=common.read_json(pointer)
    (tmp_path/pointer_data['current']['file']).write_bytes(b'broken')
    assert training.load_checkpoint(pointer)['step']==1
    training.save_checkpoint(tmp_path,recovered,other,2,replay,stub,'id')
    assert common.read_json(pointer)['previous']['step']==1


def test_mixture_density_has_finite_loss_gradient_and_sample():
    import torch
    torch.manual_seed(3);model=long_term.build_mixture(16)
    z=torch.randn(8,16);y=torch.randn(8,6,2)
    loss=model.nll(z,y);assert torch.isfinite(loss)
    loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model(z).shape==(8,6,2)


def test_budget_scope_frozen_cap_and_parent_pause(tmp_path,monkeypatch):
    monkeypatch.setattr(runtime,'ROOT',tmp_path)
    run=tmp_path/'chain'/'child';run.mkdir(parents=True)
    budget=runtime.Budget(run,1);budget.tick()
    (run.parent/'STOP').write_text('pause')
    with pytest.raises(runtime.Paused):budget.tick()
    assert (run/'PAUSE_REQUEST.json').exists()
    with pytest.raises(ValueError):runtime.Budget(run,2)


def test_no_sensitive_method_without_mechanism_signal(tmp_path):
    (tmp_path/'long_term/mechanism').mkdir(parents=True)
    common.write_json(tmp_path/'long_term/mechanism/RESULT.json',{'method_admitted':False})
    out=tmp_path/'sensitive';out.mkdir()
    long_term.sensitive_method(contract.recipe(),tmp_path,out)
    result=common.read_json(out/'RESULT.json')
    assert result['status']=='CONDITION_NOT_MET' and not result['training_executed']


def test_chain_skips_committed_stages_and_rejects_drift(tmp_path,monkeypatch):
    cfg=contract.recipe();cfg['digest']='mock'
    monkeypatch.setattr(contract,'validate',lambda *a,**kw:None)
    monkeypatch.setattr(contract,'seed_audit',lambda *a:None)
    monkeypatch.setattr(contract,'source_identity',lambda:{'source':'same'})
    targets=[('a','train',tmp_path/'a',[]),('paper','paper',tmp_path/'paper',[])]
    monkeypatch.setattr(pipeline,'stages',lambda *a:targets)
    calls=[]
    class Child:
        pid=100;returncode=0
        def __init__(self,args,**kw):
            target=Path(args[args.index('--run')+1]);calls.append(str(target))
            common.write_json(target/'RESULT.json',{'status':'COMPLETE'})
        def poll(self):return 0
    monkeypatch.setattr(pipeline.subprocess,'Popen',Child)
    assert pipeline.chain(cfg,tmp_path,'mock',include_long_term=False)['status']=='COMPLETE'
    assert len(calls)==2
    pipeline.chain(cfg,tmp_path,'mock',include_long_term=False)
    assert len(calls)==2
    common.write_json(tmp_path/'a/RESULT.json',{'status':'changed'})
    with pytest.raises(ValueError):pipeline.chain(cfg,tmp_path,'mock',include_long_term=False)


def test_nested_resume_consumes_only_exact_child_after_owner_exit(tmp_path,monkeypatch):
    parent=tmp_path/'parent';child=parent/'child';child.mkdir(parents=True)
    common.write_json(parent/'PAUSE_REQUEST.json',{'child_run':str(child)})
    common.write_json(child/'PAUSE_REQUEST.json',{'boundary':'safe'})
    visited=[]
    monkeypatch.setattr(common,'owner_alive',lambda path:False)
    monkeypatch.setattr(pipeline.cycle_control,'resume',lambda path,**kw:visited.append(Path(path)))
    pipeline.resume_target(parent,'mock')
    assert visited==[child,parent]
    common.write_json(child/'BUDGET_EXHAUSTED.json',{'spent':1})
    with pytest.raises(ValueError):pipeline.resume_target(parent,'mock')


def test_final_paper_rebuild_uses_real_rows_and_eight_costs(tmp_path):
    from research.p1_closeout import paper
    run=tmp_path/'run';run.mkdir()
    rows={name:[{'model':name,'reset_seed':1,'success':True,'valid':True,'stage':'complete'}] for name in evaluation.model_names()}
    summary={name:evaluation.summarize(v) for name,v in rows.items()}
    analysis={'summary':summary,'rows':rows,'paired':{},'hold_diagnostic_vs_historical_fte':{'difference_pp':0}}
    common.write_json(run/'ANALYSIS.json',analysis)
    common.write_json(run/'diagnostic/hold/RESULT.json',{'summary':summary['hold']})
    for name in rows:
        common.write_json(run/'cost'/name/'RESULT.json',{'parameters_total':1000,'warm_ms_p50':1.,'warm_ms_p95':2.})
    cfg=contract.recipe();cfg['digest']='mock'
    result=paper.build(cfg,run,output=tmp_path/'paper')
    assert result['status']=='COMPLETE'
    assert 'Pending' not in (tmp_path/'paper/main_table.md').read_text(encoding='utf-8')
    assert len((tmp_path/'paper/episodes.csv').read_text(encoding='utf-8').splitlines())==9
    assert len(common.read_json(tmp_path/'paper/behavior_examples.json')['examples'])==8
    assert all((tmp_path/f'paper/figure_{i}.png').is_file() for i in range(1,5))
