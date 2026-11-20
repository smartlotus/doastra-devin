from pathlib import Path
import copy
import pytest
from research.p1_closeout import generative_phase as g1, contract, runtime
from research.skill_recovery import common


def fixture_config():
    cfg=contract.recipe();cfg['digest']='mock';cfg['g1']={'states':20};cfg['runtime_sources']={'only-required.py':'pinned'}
    return cfg


def test_g1_steps_exclude_completed_p1_and_later_research(tmp_path):
    items=g1.steps(fixture_config(),tmp_path)
    assert [name for name,_,_,_ in items]==['train_6101','evaluate_6101','train_6102','evaluate_6102']
    assert [kind for _,kind,_,_ in items]==['train','evaluate','train','evaluate']
    assert all('long_term' in str(target) for *_,target in items)


def test_scoped_bind_does_not_inherit_editorial_sources(tmp_path):
    cfg=fixture_config()
    runtime.bind(tmp_path,cfg,extra={'seed':6101})
    saved=common.read_json(tmp_path/'P1_IDENTITY.json')
    assert saved['sources']==cfg['runtime_sources']
    other=copy.deepcopy(cfg);other['runtime_sources']['only-required.py']='changed'
    with pytest.raises(ValueError,match='identity changed'):runtime.bind(tmp_path,other,extra={'seed':6101})


def test_g1_chain_skips_complete_and_preserves_pause(tmp_path,monkeypatch):
    monkeypatch.setattr(g1,'validate',lambda cfg:None)
    monkeypatch.setattr(g1.contract,'seed_audit',lambda *a,**k:{'conflicts':[]})
    monkeypatch.setattr(g1,'ROOT',tmp_path)
    monkeypatch.setattr(g1,'report',lambda cfg,run:{'status':'COMPLETE'})
    calls=[]
    class Child:
        pid=123;returncode=0
        def __init__(self,args,**kwargs):
            path=Path(args[args.index('--run')+1]);calls.append(path)
            common.write_json(path/'RESULT.json',{'status':'COMPLETE'})
        def poll(self):return 0
    monkeypatch.setattr(g1.subprocess,'Popen',Child)
    cfg=fixture_config()
    result=g1.chain(cfg,tmp_path,'test-only')
    assert result['status']=='COMPLETE' and len(calls)==4
    g1.chain(cfg,tmp_path,'test-only');assert len(calls)==4
    common.write_json(calls[0]/'RESULT.json',{'status':'tampered'})
    with pytest.raises(ValueError,match='receipt drift'):g1.chain(cfg,tmp_path,'test-only')
    fresh=tmp_path/'paused';fresh.mkdir();(fresh/'STOP').write_text('test pause')
    assert g1.chain(cfg,fresh,'test-only')['status']=='PAUSED'
    assert len(calls)==4


def test_status_is_read_only_and_resume_cannot_create_run(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(g1,'ROOT',tmp_path)
    target=tmp_path/'not_started'
    g1.main(['status','--run',str(target)])
    assert 'PREPARED_NOT_LAUNCHED' in capsys.readouterr().out and not target.exists()
    with pytest.raises(ValueError,match='existing run'):g1.resume(target,fixture_config(),'test')


def test_prepare_filters_cubeplace_and_preserves_original_contract(tmp_path,monkeypatch):
    monkeypatch.setattr(g1,'ROOT',tmp_path);monkeypatch.setattr(g1,'RUN',tmp_path/'newrun')
    monkeypatch.setattr(g1,'PLAN',tmp_path/'plan')
    monkeypatch.setattr(g1,'CONFIG',tmp_path/'plan/CONTRACT.json')
    monkeypatch.setattr(g1.contract,'PLAN',tmp_path/'p1plan');monkeypatch.setattr(g1.contract,'RUN',tmp_path/'p1run')
    relevant=tmp_path/'teacher.pt';relevant.write_bytes(b'teacher')
    cube=tmp_path/'extensions/manipulation_lab/old.py';cube.parent.mkdir(parents=True);cube.write_bytes(b'old')
    original=contract.recipe();original['inputs']={str(relevant):common.sha256_file(relevant),str(cube):common.sha256_file(cube)}
    original['digest']='old-frozen';common.write_json(tmp_path/'p1plan/CONTRACT.json',original)
    common.write_json(tmp_path/'p1run/PIPELINE_STATE.json',{'status':'COMPLETE','include_long_term':False,'completed_utc':'2026-10-09T10:04:49Z'})
    cube.write_bytes(b'unrelated-concurrent-edit')
    monkeypatch.setattr(g1,'sources',lambda:{'scoped.py':'fixed'})
    monkeypatch.setattr(g1.contract,'seed_audit',lambda *args,**kwargs:{'conflicts':[]})
    cfg=g1.prepare()
    assert str(cube) not in cfg['inputs'] and cfg['inputs'][str(relevant)]==original['inputs'][str(relevant)]
    assert common.read_json(tmp_path/'p1plan/CONTRACT.json')==original
    assert not (tmp_path/'newrun').exists() and cfg['g1']['total_evaluation_episodes']==80
    g1.validate(cfg)
    relevant.write_bytes(b'bad')
    with pytest.raises(ValueError,match='input drift'):g1.validate(cfg)


def test_g1_report_reconciles_paired_records(tmp_path):
    from research.p1_closeout.evaluation import summarize
    cfg=fixture_config()
    for seed in cfg['train_seeds']:
        folder=tmp_path/'long_term'/f'generative_eval_{seed}'
        rows={}
        for name in ('fte','mixture'):
            values=[]
            for index in range(20):
                row={'reset_seed':1000+index,'initial_state_sha256':f'physical-{index}',
                     'success':index<(10 if name=='fte' else 12),'valid':True,'stage':'complete'}
                common.episode_unit(folder,'longterm',f'{name}|{row["reset_seed"]}',row=row,arrays={})
                values.append(row)
            rows[name]=values
        common.write_json(folder/'RESULT.json',{'rows':rows,'summary':{name:summarize(value) for name,value in rows.items()}})
    result=g1.report(cfg,tmp_path)
    assert result['total_episodes']==80 and result['new_trainings']==2
    assert result['decision']=='CONSISTENT_DEVELOPMENT_GAIN' and not result['independent_confirmation']
    assert (tmp_path/'RESULT_REPORT.md').is_file()
