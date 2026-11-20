from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from research.skill_recovery import common
from research.multiroot_correction import config,features,expert,data
from test_multiroot_correction_rollouts import world,case_fixture


def test_synchronized_live_expert_chunk_and_legal_feature_windows(tmp_path,world,monkeypatch):
    b,s,initial,success,calls=world;c,l,_=case_fixture(tmp_path,'expert',0,78)
    c.update(expert={},run='unused',parity_atol=1e-10,truth_atol=1e-8,scope='fixture')
    case=dict(key='6101|visit|1',cut_step=72,source_seed=6101,root_seed=1)
    packet=initial(72)
    # native packet codecs are the fake world's own, not a physics engine.
    from research.multiroot_correction import rollouts
    monkeypatch.setattr(expert.native,'arrays',rollouts.native_entry.arrays)
    monkeypatch.setattr(expert.native,'from_arrays',rollouts.native_entry.from_arrays)
    monkeypatch.setattr(expert.native,'restore',rollouts.native_entry.restore)
    monkeypatch.setattr(expert,'integration',rollouts.integration)
    monkeypatch.setattr(expert,'progress',lambda *a,**k:None)
    common.episode_unit(tmp_path,'cuts',case['key'],row=dict(contract_digest='fixture'),arrays=expert.native.arrays(packet))
    fakeworld=SimpleNamespace(backend=b,env=b.env,truth=rollouts.native.World(b).truth)
    path=np.full((6,2),.15,np.float32);success[0]=78
    states=[fakeworld.truth()];integrations=[rollouts.integration(b)]
    for action in path:b.env.step(action);states.append(fakeworld.truth());integrations.append(rollouts.integration(b))
    predicted=expert.storage.trace_arrays(states,integrations,path);b.env.current_step=72
    trial=case['key']+'|sweep|0|0'
    common.episode_unit(tmp_path,'trials',trial,row=dict(status='COMPLETE',contract_digest='fixture',case_key=case['key'],step=72),arrays=predicted)
    def select(run,c,case,world,history,state,ledger,show):
        state.update(phase='live',selected_trial=trial,path_offset=0)
    monkeypatch.setattr(expert.search,'select',select)
    monkeypatch.setattr(expert,'qualify',lambda *a:None)
    detail=expert.SpecialistLedger(tmp_path,expert.specialist_config(c,[case]),l);detail.activate(case['key'])
    row=expert.continue_case(tmp_path,detail.c,case,fakeworld,detail)
    result=expert.qualified_fragment(tmp_path,detail.c,case,row)
    assert result['executed_h6_labels_valid'] and result['controls']==6
    meta,fragment=common.episode_unit(tmp_path,'corrective_fragments',case['key'])
    assert len(fragment['cam_top'])==8 and meta['qualified']
    windows=list(features.selection.h6_windows(fragment));assert len(windows)==1
    assert np.array_equal(windows[0][2],path) and l.state['actual_live_controls']==6
    detail.close();l.close()


def test_cached_features_preserve_physical_label_and_no_encoder_restart(tmp_path,monkeypatch):
    c,l,_=case_fixture(tmp_path,'features',0,78)
    stats_path=tmp_path/'stats.json'
    # Reuse the real immutable action-normalization schema without constructing a model.
    bindings=common.read_json(config.REPORT/'FEASIBILITY_BINDINGS.json')
    common.write_json(stats_path,bindings['action_stats']);c['historical_training']=dict(action_stats=str(stats_path))
    calls=[];closed=[]
    encoder=SimpleNamespace(conditioning=lambda history:(calls.append(len(history)) or np.zeros(266,np.float32)))
    monkeypatch.setattr(features,'make_encoder',lambda run:encoder)
    monkeypatch.setattr(features,'release_encoder',lambda value:closed.append(value is not None))
    image=(np.arange(224*224*3,dtype=np.uint32)%255).astype(np.uint8).reshape(224,224,3)
    keys=[]
    for root in range(6):
        key=str(root);keys.append(key)
        fragment=dict(cam_top=np.stack([image]*8),cam_side=np.stack([image]*8),joint_state=np.zeros((8,5),np.float32),
            action_xy=np.full((6,2),.15,np.float32))
        common.episode_unit(tmp_path,'corrective_fragments',key,row=dict(contract_digest='fixture',qualified=True,root_seed=root),arrays=fragment)
    gate=dict(admitted=True,eligible=keys)
    pool=features.extract(c,l,gate)
    assert pool['z'].shape==(6,266) and pool['labels'].shape==(6,6,2) and calls==[2]*6 and closed==[True]
    used=deepcopy(l.state['used'])
    again=features.extract(c,l,gate)
    assert np.array_equal(pool['labels'],again['labels']) and l.state['used']==used and calls==[2]*6
    l.close()
