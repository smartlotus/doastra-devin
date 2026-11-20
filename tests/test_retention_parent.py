"""CPU checks for C008's parent selection and no-replay resume boundary."""
from types import SimpleNamespace
import pytest
from research import retention_parent as d

def fixture_config():
    return dict(digest='fixture',models=['parent_6101','parent_6102'],
        endpoints={f'parent_{s}':dict(folder=f'runs/parent{s}',sha256=str(s),seed=s) for s in (6101,6102)},
        retention_state=dict(initial_state_sha256='initial'),caps=d.CAPS,
        phase_caps=dict(retention=d.CAPS),phase_seconds=dict(retention=600),seconds_cap=600,
        logical_storage_cap_bytes=d.MAX_STORAGE,storage=dict(safe_unit_write_bytes=100,free_floor_bytes=100))

def test_two_fresh_worlds_and_untouched_3600_loads(tmp_path,monkeypatch):
    c=fixture_config();built=[];released=[];loads=[]
    ledger=SimpleNamespace(run=tmp_path,boundary=lambda:None,reserve=lambda **kw:None)
    monkeypatch.setattr(d.evaluation,'retained_packet',lambda c:'exact-native')
    monkeypatch.setattr(d.previous,'restorer',lambda *a:'strict-original-restore')
    monkeypatch.setattr(d.common,'episode_unit',lambda *a:None)
    def backend():
        b=object();built.append(b);return b,{}
    def student(c,folder,sha,steps,l):
        loads.append((str(folder),sha,steps));return SimpleNamespace(close=lambda:None)
    def run(c,l,case,packet,b,get_student,**kw):
        assert case['start_step']==870 and case['limit']==1000 and packet=='exact-native'
        assert kw['restore_callback']=='strict-original-restore';get_student();get_student()
        return dict(model=case['model']),{}
    monkeypatch.setattr(d.rollouts,'run',run)
    assert set(d.measure(c,ledger,backend,student,released.append))==set(c['models'])
    assert len(built)==2 and built[0] is not built[1] and released==built
    assert loads==[(str(d.ROOT/'runs/parent6101'),'6101',3600),(str(d.ROOT/'runs/parent6102'),'6102',3600)]

def test_committed_parent_skipped_without_loading_backend(tmp_path,monkeypatch):
    c=fixture_config();seen=[]
    monkeypatch.setattr(d.evaluation,'retained_packet',lambda c:object())
    monkeypatch.setattr(d.common,'episode_unit',lambda *a:({'valid':True},{}))
    monkeypatch.setattr(d.data,'validate_rollout',lambda *a:seen.append(a[1]['model']))
    def forbidden(*a):raise AssertionError('completed parent cannot execute again')
    assert len(d.measure(c,SimpleNamespace(run=tmp_path),forbidden,forbidden,forbidden))==2
    assert seen==c['models']

def test_cap_and_unknown_forward_prevent_more_work(tmp_path):
    c=fixture_config();ledger=d.Ledger(tmp_path,c)
    ledger.reserve(student_calls=44)
    with pytest.raises(d.Exhausted):ledger.reserve(student_calls=1)
    ledger.state['pending_forward']=dict(stage='queries',key='uncommitted',identity={})
    with pytest.raises(d.previous.UnknownWork):ledger.reconcile()
    assert ledger.state['used']['student_calls']==44
    ledger.close()

def test_partial_world_is_released_on_policy_failure(tmp_path,monkeypatch):
    c=fixture_config();released=[];b=object()
    monkeypatch.setattr(d.evaluation,'retained_packet',lambda c:object())
    monkeypatch.setattr(d.common,'episode_unit',lambda *a:None)
    monkeypatch.setattr(d.previous,'restorer',lambda *a:object())
    monkeypatch.setattr(d.rollouts,'run',lambda *a,**k:(_ for _ in ()).throw(ValueError('technical')))
    ledger=SimpleNamespace(run=tmp_path,boundary=lambda:None,reserve=lambda **kw:None)
    with pytest.raises(ValueError,match='technical'):d.measure(c,ledger,lambda:(b,{}),release_backend=released.append)
    assert released==[b]
