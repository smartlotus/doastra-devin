"""C006 paths only; all environments/renderers in this file are CPU fakes."""
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager
import json,sys
import numpy as np
import pytest
from research import restore_observation as d
from research.skill_recovery import common

def cfg():return dict(digest='C006_fixture',cases=d.CASES,caps=dict(d.CAPS),case_controls={x['key']:0 for x in d.CASES},seconds_cap=300)
def frame(value=0):return dict(cam_top=np.full((4,4,3),value,np.uint8),cam_side=np.zeros((4,4,3),np.uint8),**{n:0. for n in common.STATE_NAMES})
def packet():
    window=[frame(),frame()]
    return dict(window=window,input_sha256=d.arrays_digest(d.query_data(window)),current_step=72,absolute_horizon=1000,target_xy=None,rng={},
        integration=np.full(130,72.),body_pos=np.zeros((2,3)),body_quat=np.ones((2,4)),native_data_bytes=b'fixture',native_data_sha256='source')
def snap(b,save=False):return dict(time=float(b.env.t)),dict(integration=np.full(130,b.env.t),body_pos=np.zeros((2,3)),body_quat=np.ones((2,4)))

def fake_commit(l,case,strict='MATCH'):
    key=case['key'];l.begin_unit(key)
    raw=dict(raw_current__cam_top=np.zeros((4,4,3),np.uint8),raw_current__cam_side=np.zeros((4,4,3),np.uint8),raw_current__joint_state=np.zeros(5))
    common.episode_unit(l.run,'observation_payload',key,row=dict(contract_digest=l.c['digest'],case_key=key,actual_saved_before_original_assertion=True),arrays=raw)
    row=dict(contract_digest=l.c['digest'],key=key,strict=strict,payload_receipt_sha256=common.sha256_file(d.unit_paths(l.run,'observation_payload',key)[0]))
    common.episode_unit(l.run,'outcomes',key,row=row,arrays={});l.finish_unit(key)
    for name,n in [('restores',1),('observations',1),('renders',2)]:
        for _ in range(n):l.actual(name)
    return row

def test_uint8_metrics_do_not_wrap_and_locate_pixel():
    expected=np.array([[[0,255,1]]],np.uint8);actual=np.array([[[255,0,1]]],np.uint8)
    m=d.difference(expected,actual)
    assert m['max_abs']==255 and m['differing_elements']==2 and m['differing_pixels']==1
    assert m['first_difference']==[0,0,0] and m['max_abs_per_channel']==[255,255,0]

@pytest.mark.parametrize('mismatch',[False,True])
def test_actual_is_durable_before_original_strict_check(tmp_path,monkeypatch,mismatch):
    c=cfg();ledger=d.Ledger(tmp_path,c);phase={'value':'INIT'};actual=frame(255 if mismatch else 0)
    b=SimpleNamespace(env=SimpleNamespace(t=0.,get_observation=lambda:None));calls=[]
    monkeypatch.setattr(d,'read_packet',lambda c,case:packet())
    def getter(env):calls.append('getter');return actual
    def restore(b,p,charge):
        charge();b.env.t=72.;got=b.env.get_observation();assert got is actual
        payload=common.episode_unit(tmp_path,'observation_payload',d.CASES[0]['key']);assert payload is not None
        assert payload[0]['actual_saved_before_original_assertion']
        assert np.array_equal(payload[1]['raw_current__cam_top'],actual['cam_top'])
        calls.append('strict_original_check')
        if mismatch:raise d.native.TechnicalError(d.MISMATCH)
    row=d.observe_unit(c,ledger,d.CASES[0],b,phase,getter,snapshotter=snap,restore=restore)
    assert row['strict']==('MISMATCH' if mismatch else 'MATCH') and calls==['getter','strict_original_check']
    assert ledger.state['pending'] is None and ledger.state['actual']['observations']==1
    assert ledger.state['used']['observations']==1 and ledger.state['used']['controls']==0
    ledger.close()

def test_missing_getter_evidence_is_not_a_valid_observation(tmp_path,monkeypatch):
    c=cfg();ledger=d.Ledger(tmp_path,c);b=SimpleNamespace(env=SimpleNamespace(t=0.,get_observation=lambda:None))
    monkeypatch.setattr(d,'read_packet',lambda *a:packet())
    with pytest.raises(RuntimeError,match='saved observation'):
        d.observe_unit(c,ledger,d.CASES[0],b,{'value':'INIT'},lambda env:frame(),snapshotter=snap,restore=lambda b,p,f:f())
    assert ledger.state['pending'] is not None
    ledger.close();again=d.Ledger(tmp_path,c)
    with pytest.raises(d.UnknownWork):again.reconcile()
    assert again.state['used']['observations']==1;again.close()

def test_observation_state_mutation_is_invalid_but_actual_is_retained(tmp_path,monkeypatch):
    c=cfg();ledger=d.Ledger(tmp_path,c);b=SimpleNamespace(env=SimpleNamespace(t=0.,get_observation=lambda:None))
    monkeypatch.setattr(d,'read_packet',lambda *a:packet())
    def getter(env):env.t+=1.;return frame()
    def restore(b,p,f):f();b.env.t=72.;b.env.get_observation()
    with pytest.raises(RuntimeError,match='mutated integration/time'):
        d.observe_unit(c,ledger,d.CASES[0],b,{'value':'INIT'},getter,snapshotter=snap,restore=restore)
    assert common.episode_unit(tmp_path,'observation_payload',d.CASES[0]['key'])
    assert common.episode_unit(tmp_path,'outcomes',d.CASES[0]['key']) is None
    assert ledger.state['pending'] is not None;ledger.close()

def test_repeated_getter_is_prevented_not_extra_rendered(tmp_path,monkeypatch):
    c=cfg();ledger=d.Ledger(tmp_path,c);b=SimpleNamespace(env=SimpleNamespace(t=0.,get_observation=lambda:None));calls=[]
    monkeypatch.setattr(d,'read_packet',lambda *a:packet())
    def restore(b,p,f):f();b.env.t=72.;b.env.get_observation();b.env.get_observation()
    with pytest.raises(RuntimeError,match='second getter'):
        d.observe_unit(c,ledger,d.CASES[0],b,{'value':'INIT'},lambda env:(calls.append(1) or frame()),snapshotter=snap,restore=restore)
    assert calls==[1] and common.episode_unit(tmp_path,'observation_payload',d.CASES[0]['key'])
    assert ledger.state['actual']['observations']==1;ledger.close()

@contextmanager
def no_hardware_guard(ledger):yield {'value':'INIT'},None

@pytest.mark.parametrize('p_result,expected_count',[('MATCH',3),('MISMATCH',2)])
def test_registered_sequence_and_positive_reference_stop(tmp_path,p_result,expected_count):
    c=cfg();ledger=d.Ledger(tmp_path,c);order=[];backends=[]
    def factory():
        b=SimpleNamespace(env=SimpleNamespace(_obs=None,current_step=0),bundle=None);backends.append(b);return b,{}
    def unit(c,l,case,b,*args):
        order.append((case['key'],id(b)))
        return fake_commit(l,case,p_result if case['key']=='P_fresh_B' else 'MISMATCH')
    rows=d.run_sequence(c,ledger,factory,lambda b:None,no_hardware_guard,unit)
    assert len(rows)==expected_count and len(backends)==2
    assert [n for n,_ in order]==[x['key'] for x in d.CASES[:expected_count]]
    if expected_count==3:assert order[1][1]==order[2][1] and order[0][1]!=order[1][1]
    ledger.close()

def test_safe_pause_skips_complete_unit_on_restart_without_replay(tmp_path):
    c=cfg();l=d.Ledger(tmp_path,c);order=[];built=[];once=[True]
    def factory():
        b=SimpleNamespace(env=SimpleNamespace(_obs=None,current_step=0),bundle=None);built.append(b);return b,{}
    def unit(c,l,case,b,*args):
        order.append(case['key']);row=fake_commit(l,case)
        if once[0]:once[0]=False;(tmp_path/'STOP').write_text('isolated fixture')
        return row
    with pytest.raises(d.Paused):d.run_sequence(c,l,factory,lambda b:None,no_hardware_guard,unit)
    l.close();(tmp_path/'STOP').unlink();again=d.Ledger(tmp_path,c);again.reconcile()
    rows=d.run_sequence(c,again,factory,lambda b:None,no_hardware_guard,unit)
    assert order==[x['key'] for x in d.CASES] and len(built)==2 and d.classify(rows)=='NON_REPRODUCED_UNKNOWN'
    assert again.state['used']['observations']==3;again.close()

def test_zero_call_guards_block_physics_reset_neural_work_and_init_render(tmp_path,monkeypatch):
    calls=[]
    class Env:
        def step(self,*a):calls.append('step')
        def reset(self,*a):calls.append('reset')
        def get_observation(self):calls.append('observation')
    class Renderer:
        def render(self):calls.append('render');return np.zeros((4,4,3),np.uint8)
    class Module:
        def __init__(self):calls.append('model')
        def _call_impl(self,*a):calls.append('forward')
    mj=SimpleNamespace(Renderer=Renderer,**{n:lambda *a:calls.append('physics') for n in ['mj_step','mj_step1','mj_step2','mj_forward']})
    torch=SimpleNamespace(load=lambda *a:calls.append('load'),nn=SimpleNamespace(Module=Module))
    monkeypatch.setitem(sys.modules,'mujoco',mj);monkeypatch.setitem(sys.modules,'torch',torch)
    monkeypatch.setitem(sys.modules,'env_gym_ee',SimpleNamespace(PushT=Env))
    l=d.Ledger(tmp_path,cfg())
    with d.guards(l) as (phase,getter):
        for f in [lambda:mj.mj_step(None,None),lambda:Env().reset(),lambda:torch.load('none'),lambda:Module(),lambda:Renderer().render()]:
            with pytest.raises(RuntimeError):f()
        assert not calls
        phase['value']='GETTER';Renderer().render();assert calls==['render']
    assert l.state['actual']['renders']==1 and l.state['used']['controls']==0;l.close()

def test_payload_storage_cap_rejects_before_atomic_write(tmp_path,monkeypatch):
    monkeypatch.setattr(d,'BYTE_CAP',100)
    with pytest.raises(d.Exhausted):d.ensure_storage(tmp_path,dict(raw=np.zeros(100,np.uint8)))

@pytest.mark.parametrize('damage',['missing_payload','missing_outcome','orphan_raw','unbilled_outcome'])
def test_inconsistent_durable_units_never_replay_or_construct_backend(tmp_path,damage):
    l=d.Ledger(tmp_path,cfg());fake_commit(l,d.CASES[0]);key=d.CASES[0]['key']
    if damage=='missing_payload':
        for p in d.unit_paths(tmp_path,'observation_payload',key):p.unlink()
    elif damage=='missing_outcome':
        for p in d.unit_paths(tmp_path,'outcomes',key):p.unlink()
    elif damage=='orphan_raw':d.unit_paths(tmp_path,'observation_payload',key)[0].unlink()
    else:l.state['committed'][key]=0;l.save()
    calls=[]
    with pytest.raises(d.UnknownWork):d.run_sequence(l.c,l,lambda:calls.append('forbidden factory'),lambda b:None,no_hardware_guard)
    assert not calls;l.close()

@pytest.mark.parametrize('p_strict,terminal',[('MATCH',True),('MISMATCH',False)])
def test_stop_after_p_is_terminal_partial_or_completed_skip(tmp_path,p_strict,terminal):
    l=d.Ledger(tmp_path,cfg());built=[];released=[]
    def factory():
        b=SimpleNamespace(env=SimpleNamespace(_obs=None,current_step=0),bundle=None);built.append(b);return b,{}
    def unit(c,l,case,b,*a):
        row=fake_commit(l,case,p_strict if case['key']=='P_fresh_B' else 'MATCH')
        if case['key']=='P_fresh_B':(tmp_path/'STOP').write_text('fixture')
        return row
    if terminal:
        with pytest.raises(d.StoppedPartial):d.run_sequence(l.c,l,factory,released.append,no_hardware_guard,unit)
    else:
        rows=d.run_sequence(l.c,l,factory,released.append,no_hardware_guard,unit);assert len(rows)==2;l.audit(rows)
    assert len(built)==len(released)==2 and l.state['actual']['observations']==2;l.close()

def test_unexpected_error_after_actual_records_phase_and_payload(tmp_path,monkeypatch):
    l=d.Ledger(tmp_path,cfg());b=SimpleNamespace(env=SimpleNamespace(t=0.,get_observation=lambda:None))
    monkeypatch.setattr(d,'read_packet',lambda *a:packet())
    def restore(b,p,f):f();b.env.t=72.;b.env.get_observation();raise ValueError('post-observation failure fixture')
    with pytest.raises(ValueError):d.observe_unit(l.c,l,d.CASES[0],b,{'value':'INIT'},lambda env:frame(),snapshotter=snap,restore=restore)
    failure=json.loads(next((tmp_path/'failures').glob('*.json')).read_text())
    assert failure['exception_type']=='ValueError' and failure['stage']=='original_native_restore_after_saved_observation'
    assert Path(failure['payload_receipt']).exists() and failure['payload_receipt_sha256']
    assert common.episode_unit(tmp_path,'outcomes',d.CASES[0]['key']) is None;l.close()

def test_final_actual_count_disagreement_cannot_complete(tmp_path):
    l=d.Ledger(tmp_path,cfg());rows=[fake_commit(l,d.CASES[0])];l.reserve(backends=1);l.actual('backends');l.audit(rows)
    l.state['actual']['renders']=1
    with pytest.raises(RuntimeError,match='resources disagree'):l.audit(rows)
    l.close()

def test_execute_persists_nonresumable_partial_terminal_after_stop(tmp_path,monkeypatch):
    c=cfg();original=d.run_sequence
    monkeypatch.setattr(d,'RUN',tmp_path);monkeypatch.setattr(d,'validate',lambda c:c)
    @contextmanager
    def session(*a,**kw):yield
    monkeypatch.setattr(common,'worker_session',session)
    def factory():return SimpleNamespace(env=SimpleNamespace(_obs=None,current_step=0),bundle=None),{}
    def unit(c,l,case,b,*a):
        row=fake_commit(l,case)
        if case['key']=='P_fresh_B':(tmp_path/'STOP').write_text('fixture')
        return row
    monkeypatch.setattr(d,'run_sequence',lambda c,l:original(c,l,factory,lambda b:None,no_hardware_guard,unit))
    d.execute(c)
    result=common.read_json(tmp_path/'RESULT.json')
    assert result['status']=='STOPPED_PARTIAL' and result['protocol_complete'] is False and result['automatic_resume'] is False
    assert len(result['rows'])==2 and result['budget']['session_open'] is False

def test_stop_after_backend_before_first_observation_never_reconstructs(tmp_path):
    c=cfg();l=d.Ledger(tmp_path,c);calls=[]
    def factory():
        calls.append('backend');(tmp_path/'STOP').write_text('fixture after init')
        return SimpleNamespace(env=SimpleNamespace(_obs=None,current_step=0),bundle=None),{}
    def unit(c,l,case,b,*a):return fake_commit(l,case)
    with pytest.raises(d.StoppedPartial,match='without committed observation'):
        d.run_sequence(c,l,factory,lambda b:None,no_hardware_guard,unit)
    assert l.state['actual']['backends']==1 and l.state['actual']['observations']==0 and l.state['pending'] is None
    l.close();(tmp_path/'STOP').unlink();again=d.Ledger(tmp_path,c)
    with pytest.raises(d.StoppedPartial):d.run_sequence(c,again,factory,lambda b:None,no_hardware_guard,unit)
    assert calls==['backend'];again.close()
