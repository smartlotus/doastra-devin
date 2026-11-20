from types import SimpleNamespace
from pathlib import Path
import pytest
from research import corrective_behavior as d

def config():
    names=['parent_6102','c009_corrective_6102','dose_control_6102','parent_replay_6102']
    return dict(models=names,endpoints={n:dict(folder='runs/'+n,sha256=n,optimizer_steps=3600 if i==0 else 3800) for i,n in enumerate(names)},
        cases=[dict(root_seed=x,key=str(x),initial_state_sha256=str(x),input_sha256='input',native_data_sha256='native') for x in range(2306101612,2306101618)])

def test_exact24_fresh_worlds_with_one_fixed_student_per_model(tmp_path,monkeypatch):
    c=config();built=[];released=[];loads=[];visited=[]
    ledger=SimpleNamespace(run=tmp_path,boundary=lambda:None,reserve=lambda **kw:None)
    monkeypatch.setattr(d.common,'episode_unit',lambda *a:None)
    monkeypatch.setattr(d.original,'restorer',lambda *a:'strict')
    def backend():
        b=object();built.append(b);return b,{}
    def student(c,folder,sha,steps,ledger):loads.append((sha,steps));return SimpleNamespace(close=lambda:None)
    def run(c,l,spec,p,b,get,**kw):
        assert kw['restore_callback']=='strict' and spec['start_step']==72 and spec['limit']==1000
        visited.append((spec['model'],spec['root_seed']));get();get();return dict(root_seed=spec['root_seed']),{}
    monkeypatch.setattr(d.rollouts,'run',run)
    result=d.measure(c,ledger,backend,student,released.append,lambda *a:dict(input_sha256='input',native_data_sha256='native'))
    assert len(built)==len(set(map(id,built)))==24 and released==built and len(loads)==4
    assert loads[0][1]==3600 and all(v[1]==3800 for v in loads[1:])
    assert all(len(v)==6 for v in result.values())
    assert [root for model,root in visited[:6]]==list(range(2306101612,2306101618))
    assert [root for model,root in visited[6:12]]==list(reversed(range(2306101612,2306101618)))

def test_completed_cases_do_not_construct_models_or_worlds(tmp_path,monkeypatch):
    c=config();seen=[]
    monkeypatch.setattr(d.common,'episode_unit',lambda *a:({},{}));monkeypatch.setattr(d.data,'validate_rollout',lambda *a:seen.append(a[1]['root_seed']))
    def forbidden(*a):raise AssertionError('completed case must not execute again')
    d.measure(c,SimpleNamespace(run=tmp_path),forbidden,forbidden,forbidden,forbidden)
    assert len(seen)==24

def test_actual_storage_count_includes_new_and_grown_files(tmp_path):
    (tmp_path/'units/q').mkdir(parents=True);p=tmp_path/'units/q/a.npz';p.write_bytes(b'12345');(tmp_path/'status.json').write_bytes(b'12')
    assert d.logical_bytes(tmp_path)==7
    p.write_bytes(b'12345678');(tmp_path/'new').write_bytes(b'123');assert d.logical_bytes(tmp_path)==13

def test_technical_restore_failure_releases_world_and_stops_matrix(tmp_path,monkeypatch):
    c=config();released=[];b=object()
    monkeypatch.setattr(d.common,'episode_unit',lambda *a:None);monkeypatch.setattr(d.original,'restorer',lambda *a:object())
    monkeypatch.setattr(d.rollouts,'run',lambda *a,**k:(_ for _ in ()).throw(ValueError('restore mismatch')))
    with pytest.raises(ValueError,match='restore mismatch'):
        d.measure(c,SimpleNamespace(run=tmp_path,boundary=lambda:None,reserve=lambda **kw:None),lambda:(b,{}),release_backend=released.append,
            packet_loader=lambda *a:dict(input_sha256='input',native_data_sha256='native'))
    assert released==[b]
