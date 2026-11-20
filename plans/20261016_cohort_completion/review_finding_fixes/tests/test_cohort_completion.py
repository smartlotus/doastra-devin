"""C007 adapters with CPU-only worlds; old search/training tests cover unchanged rules."""
from types import SimpleNamespace
from pathlib import Path
import json
import numpy as np
import pytest
from research import cohort_completion as d
from research import restore_observation as obs
from research.skill_recovery import common

def config():
    c=common.read_json(d.oldconfig.FROZEN)
    c.update(digest='C007fixture',caps=d.CAPS,phase_caps=d.PHASE_CAPS,phase_seconds=d.PHASE_SECONDS,seconds_cap=11400,
        selected=[dict(key=f'6102|visit|{n}',source_seed=6102,root_seed=n,cut_step=72,exposure_history='fixture') for n in range(2306101612,2306101618)],
        inherited_cases=[],inherited_keys=[],parent_contract_digest='oldfixture',restore_array_cap=d.RESTORE_ARRAY_CAP)
    c.pop('storage',None)
    return c

def frame(v=0):return dict(cam_top=np.full((4,4,3),v,np.uint8),cam_side=np.zeros((4,4,3),np.uint8),**{n:0. for n in common.STATE_NAMES})

@pytest.mark.parametrize('mismatch',[False,True])
def test_restore_retains_actual_before_unchanged_original_assertion(tmp_path,monkeypatch,mismatch):
    c=config();ledger=d.Ledger(tmp_path,c);actual=frame(255 if mismatch else 0);packet=dict(window=[frame(),frame()])
    packet['input_sha256']=obs.arrays_digest(obs.query_data(packet['window']))
    b=SimpleNamespace(env=SimpleNamespace(get_observation=lambda:actual))
    monkeypatch.setattr(obs,'snapshot',lambda *a:({'native_length':1,'native_sha256':'fixture'},dict(integration=np.zeros(2))))
    def original(b,p,charge):
        charge();returned=b.env.get_observation();assert returned is actual
        saved=common.episode_unit(tmp_path,'restore_observations','restore|1');assert saved and saved[0]['actual_saved_before_original_assertion']
        assert np.array_equal(saved[1]['raw_current__cam_top'],actual['cam_top'])
        if mismatch:raise d.native.TechnicalError('original mismatch fixture')
        return [p['window'][0],returned]
    restore=d.restorer(c,ledger,original)
    if mismatch:
        with pytest.raises(d.native.TechnicalError):restore(b,packet,lambda:None)
        assert len(list((tmp_path/'failures').glob('*.json')))==1
        failure=json.loads(next((tmp_path/'failures').glob('*.json')).read_text())
        payload=d.unit_files(tmp_path,'restore_observations','restore|1')[0]
        assert failure['key']=='restore|1' and Path(failure['payload_receipt'])==payload
        assert failure['payload_receipt_sha256']==common.sha256_file(payload)
    else:assert restore(b,packet,lambda:None)[1] is actual
    assert b.env.get_observation() is actual and ledger.state['restore_observation_attempts']==1;ledger.close()

@pytest.mark.parametrize('fail_first',[False,True])
def test_each_selected_entry_is_fresh_and_technical_mismatch_stops(tmp_path,monkeypatch,fail_first):
    c=config();ledger=d.Ledger(tmp_path,c);built=[];released=[];visited=[]
    def factory():
        b=SimpleNamespace(identity=len(built));built.append(b);return b,{}
    monkeypatch.setattr(d.native,'World',lambda b:b);monkeypatch.setattr(d,'entry_packet',lambda *a:object())
    def continued(run,special,case,world,detail,**kw):
        visited.append((case['key'],world))
        assert kw['restore_callback'] and kw['source_loader']
        if fail_first:raise d.native.TechnicalError('strict mismatch fixture')
        row=dict(contract_digest=c['digest'],case_key=case['key'],outcome='INCOMPLETE_RESOURCE_OR_PLANNING_CAP',controls=0)
        common.episode_unit(run,'cases',case['key'],row=row,arrays={});return row
    monkeypatch.setattr(d.expert,'continue_case',continued)
    if fail_first:
        with pytest.raises(d.native.TechnicalError):d.collect(c,ledger,factory,released.append)
        assert len(built)==len(released)==1 and not (tmp_path/'CORRECTIVE_GATE.json').exists()
    else:
        gate=d.collect(c,ledger,factory,released.append)
        assert len(built)==len(released)==6 and [x[1] for x in visited]==built and not gate['admitted']
        assert ledger.state['used']['expert_attempts']==6 and ledger.state['used']['backends']==6
        assert len({id(x) for x in built})==6
    ledger.close()

def test_failed_two_source_gate_cannot_train_or_build_pool(tmp_path,monkeypatch):
    c=config();ledger=d.Ledger(tmp_path,c)
    monkeypatch.setattr(d,'collect',lambda *a:dict(admitted=False,reading='CORRECTIVE_SOURCE_SHORTAGE_CLOSE_VERSION'))
    monkeypatch.setattr(d.acquisition,'development_pool',lambda *a:pytest.fail('pool after failed gate'))
    result=d.stages(c,ledger)
    assert result['training_models']==result['evaluation_episodes']==0;ledger.close()

def test_actual_registered_pool_collision_refuses_without_trajectory_read(tmp_path,monkeypatch):
    p=tmp_path/'runs/other/units/initials/receipt.json';p.parent.mkdir(parents=True);p.write_text(json.dumps({'row':{'root_seed':2306101701}}))
    monkeypatch.setattr(d,'ROOT',tmp_path);monkeypatch.setattr(d,'RUN',tmp_path/'runs/new')
    with pytest.raises(ValueError,match='already observed'):d.pool_registry()

def test_inherited_fragment_provenance_is_explicit_and_old_metadata_untouched(tmp_path,monkeypatch):
    c=config();key='6101|visit|2306101600';c['inherited_keys']=[key]
    meta=dict(contract_digest='oldfixture',qualified=True,root_seed=2306101600,source_seed=6101)
    a=dict(action_xy=np.zeros((6,2),np.float32),joint_state=np.zeros((8,5),np.float32),physical_joint_state=np.zeros((7,5)),mocap_xy=np.zeros((7,2)))
    monkeypatch.setattr(d,'old_unit',lambda *args:(meta,a));monkeypatch.setattr(common,'sha256_file',lambda p:'pinned-fixture')
    adapted,returned=d.fragment(c,tmp_path,key)
    assert meta['contract_digest']=='oldfixture' and adapted['contract_digest']=='C007fixture' and returned is a
    assert adapted['read_only_reference']['new_demonstration'] is False and adapted['read_only_reference']['contract_digest']=='oldfixture'

def test_c007_resource_derivation_keeps_registered_scientific_workload():
    assert d.CAPS['live_controls']==1440+80000+520
    assert d.CAPS['live_substeps']+d.CAPS['trial_substeps']==10099800
    assert d.CAPS['rendered_pairs']==d.CAPS['live_controls']+40+108
    assert d.CAPS['backends']==12+2+2+2+8 and d.CAPS['encoder_loads']==2+8
    assert d.CAPS['conditioning_windows']==486+6*235 and sum(d.PHASE_SECONDS.values())==11400

def test_storage_failure_after_getter_is_unknown_and_never_reobserved(tmp_path,monkeypatch):
    c=config();l=d.Ledger(tmp_path,c);calls=[];actual=frame();packet=dict(window=[frame(),frame()])
    packet['input_sha256']=obs.arrays_digest(obs.query_data(packet['window']))
    b=SimpleNamespace(env=SimpleNamespace(get_observation=lambda:(calls.append('getter') or actual)))
    monkeypatch.setattr(obs,'snapshot',lambda *a:({'native_length':1},dict(integration=np.zeros(2))))
    def check(*a):
        if calls:raise d.storage.StorageLow('fixture post-getter storage refusal')
    monkeypatch.setattr(d.storage,'check',check)
    restore=d.restorer(c,l,lambda b,p,f:(f() or [p['window'][0],b.env.get_observation()]))
    with pytest.raises(d.UnknownObservation):restore(b,packet,lambda:None)
    assert l.state['pending_restore_observation']=='restore|1' and l.state['unknown_restore_observations']==['restore|1']
    l.close();again=d.Ledger(tmp_path,c)
    with pytest.raises(d.UnknownObservation):d.restorer(c,again,lambda *a:pytest.fail('replayed original restore'))(b,packet,lambda:None)
    assert calls==['getter'];again.close()

@pytest.mark.parametrize('foreign',[False,True])
def test_cached_gate_is_rechecked_before_any_downstream(tmp_path,monkeypatch,foreign):
    c=config();l=d.Ledger(tmp_path,c);rows=[]
    for case in c['selected']:
        r=dict(contract_digest=c['digest'],case_key=case['key'],outcome='INCOMPLETE_RESOURCE_OR_PLANNING_CAP',controls=0)
        common.episode_unit(tmp_path,'cases',case['key'],row=r,arrays={})
        rows.append(dict(r,key=case['key'],source_seed=6102,root_seed=case['root_seed'],synchronized_rgb_valid=False,executed_h6_labels_valid=False))
    gate=dict(contract_digest='foreign' if foreign else c['digest'],rows=rows,**d.selection.corrective_gate(c,rows))
    if not foreign:gate['admitted']=True
    common.write_json(tmp_path/'CORRECTIVE_GATE.json',gate)
    monkeypatch.setattr(d.acquisition,'development_pool',lambda *a:pytest.fail('pool behind invalid gate'))
    with pytest.raises(ValueError,match='cached'):d.stages(c,l)
    l.close()

def test_direct_worker_cannot_reopen_a_closed_technical_run(tmp_path,monkeypatch):
    c=config();monkeypatch.setattr(d,'RUN',tmp_path);monkeypatch.setattr(d,'validate',lambda *a,**k:c)
    common.write_json(tmp_path/'MANIFEST.json',dict(task=d.TASK,contract_digest=c['digest']))
    common.write_json(tmp_path/'PIPELINE_STATE.json',dict(status='FAILED_TECHNICAL'))
    with pytest.raises(ValueError,match='closed C007'):d.execute(c)
