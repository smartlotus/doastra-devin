import numpy as np
import pytest
from research.fixed_cadence_tail.runner import transform,verify_transform,Server
from research.fixed_cadence_tail.config import decide

def test_only_sixth_coordinate_pair_changes_after_boundary():
    raw=np.arange(12,dtype=np.float32).reshape(6,2)
    assert np.array_equal(transform(raw,594,'repeat_fifth'),raw)
    applied=transform(raw,600,'repeat_fifth')
    assert np.array_equal(applied[:5],raw[:5])
    assert np.array_equal(applied[5],raw[4])
    assert np.array_equal(raw,np.arange(12).reshape(6,2))

def test_transform_proof_rejects_wrong_lane_and_wrong_cadence():
    raw=np.arange(24,dtype=float).reshape(2,6,2)
    a={'raw_predicted_chunks':raw.copy(),'captured_predicted_chunks':raw.copy(),
       'captured_replan_steps':np.array([0,6]),'action_xy':raw.reshape(12,2).copy()}
    assert verify_transform(a,'original')['matches']
    a['captured_predicted_chunks'][0,4,0]+=1
    with pytest.raises(ValueError,match='transformation'):verify_transform(a,'original')
    a['captured_predicted_chunks']=raw.copy();a['captured_replan_steps'][1]=5
    with pytest.raises(ValueError,match='cadence'):verify_transform(a,'original')

def test_prefix_never_queries_endpoint():
    class Inner:
        calls=0
        def chunk(self,w):self.calls+=1;return np.ones((6,2))
    cfg={'prefix_steps':600,'camera_health':{'min_std_uint8':1,'max_zero_fraction':.99}}
    source={'action_xy':np.arange(2012,dtype=np.float32).reshape(-1,2)}
    inner=Inner();server=Server(cfg,source,inner,'repeat_fifth')
    image=np.arange(27,dtype=np.uint8).reshape(3,3,3);w=[{'cam_top':image,'cam_side':image}]*2
    assert np.array_equal(np.concatenate([server.chunk(w) for _ in range(100)]),source['action_xy'][:600])
    assert inner.calls==0
    server.chunk(w);assert inner.calls==1

def test_decision_requires_rescue_without_lost_reference_success():
    cfg={'models':['control_6101','candidate_6101','control_6102','candidate_6102'],
       'variants':['original','repeat_fifth'],'late_state_sha256':'s','late_camera_sha256':['c'],
       'prior_pattern':{'control_6101':True,'candidate_6101':False,'control_6102':True,'candidate_6102':True},
       'reading_rules':{k:k for k in ('same_round_reference_changed','fixed_cadence_tail_local_signal','fixed_cadence_tail_not_established')}}
    rows=[{'model':m,'variant':v,'valid':True,'camera_health_all_valid':True,'late_state_sha256':'s',
       'late_camera_sha256':['c'],'success':cfg['prior_pattern'][m] if v=='original' else True} for m in cfg['models'] for v in cfg['variants']]
    assert decide(cfg,rows)['reading']=='fixed_cadence_tail_local_signal'
    rows[-1]['success']=False
    assert decide(cfg,rows)['reading']=='fixed_cadence_tail_not_established'
    rows[0]['success']=False
    assert decide(cfg,rows)['reading']=='same_round_reference_changed'
