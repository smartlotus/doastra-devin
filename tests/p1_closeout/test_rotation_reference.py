import numpy as np
import pytest
from research.rotation_reference import config,runner
from research.skill_recovery import common
from research.p1_closeout.runtime import Paused
from research.teacher_reachability.evaluate import reserve_query

def test_cached_query_requires_both_pixels_and_full_physical_identity(tmp_path):
    inputs={'cam_top':np.ones((2,3,3,3),dtype=np.uint8),'cam_side':np.ones((2,3,3,3),dtype=np.uint8),'joint_state':np.zeros((2,5),np.float32)}
    raw=np.arange(32,dtype=np.float32).reshape(16,2)
    row={'input_sha256':runner.arrays_digest(inputs),'physical_sha256':'p'}
    common.episode_unit(tmp_path,'teacher_queries','k',row=row,arrays={**inputs,'teacher_raw_chunk':raw,'label':raw[1:7]})
    assert runner.query_cache(tmp_path,'k',inputs,'p') is not None
    with pytest.raises(ValueError,match='input/state'):runner.query_cache(tmp_path,'k',inputs,'other')
    changed={**inputs,'joint_state':np.ones((2,5),np.float32)}
    with pytest.raises(ValueError,match='input/state'):runner.query_cache(tmp_path,'k',changed,'p')

def test_seed_fixed_per_absolute_query_and_not_attempt():
    cfg={'teacher_weights_sha256':'w'};cell={'seed':10,'cut_step':48}
    assert runner.seed_for(cfg,cell,48)==runner.seed_for(cfg,cell,48)
    assert runner.seed_for(cfg,cell,54)!=runner.seed_for(cfg,cell,48)

def test_attempt_cap_is_cumulative(tmp_path):
    cfg={'max_teacher_calls':2}
    assert reserve_query(tmp_path,cfg)['attempted_calls']==1
    assert reserve_query(tmp_path,cfg)['attempted_calls']==2
    with pytest.raises(Paused):reserve_query(tmp_path,cfg)
    assert common.read_json(tmp_path/'teacher_query_ledger.json')['attempted_calls']==2

def test_complete_reference_table_classifies_mixed_without_extra_retry():
    cells=[{'id':f'{s}|{c}','cut_name':c} for s in (1,2) for c in ('early','late')]
    labels=('late_recoverability_lost','angular_reference_recoverable','bounded_reference_recovery_not_demonstrated','mixed_reference_outcomes')
    cfg={'cells':cells,'reading_rules':{l:l for l in labels}}
    rows=[{'cell_id':c['id'],'success':c['cut_name']=='early','valid':True,'camera_health_all_valid':True} for c in cells]
    assert config.decide(cfg,rows)['reading']=='late_recoverability_lost'
    rows[1]['success']=True
    assert config.decide(cfg,rows)['reading']=='mixed_reference_outcomes'
    with pytest.raises(ValueError):config.decide(cfg,rows[:3])
