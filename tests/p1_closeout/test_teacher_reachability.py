import pytest
from research.teacher_reachability import config,evaluate
from research.p1_closeout.runtime import Paused
from research.skill_recovery import common

def test_reachability_reading_does_not_claim_impossibility():
    cfg={'reading_rules':{k:k for k in ('teacher_reachability_signal','reference_fails_selected_set','mixed_reference_result')}}
    rows=[{'reset_seed':s,'success':s<4,'valid':True,'camera_health_all_valid':True} for s in range(6)]
    assert config.decide(cfg,rows)['reading']=='teacher_reachability_signal'
    for r in rows:r['success']=False
    assert config.decide(cfg,rows)['reading']=='reference_fails_selected_set'
    rows[0]['success']=True
    assert config.decide(cfg,rows)['reading']=='mixed_reference_result'
    rows[0]['camera_health_all_valid']=False
    with pytest.raises(ValueError):config.decide(cfg,rows)

def test_teacher_attempt_cap_is_cumulative_across_sessions(tmp_path):
    cfg={'max_teacher_calls':3}
    assert evaluate.reserve_query(tmp_path,cfg)['attempted_calls']==1
    assert evaluate.reserve_query(tmp_path,cfg)['attempted_calls']==2
    assert evaluate.reserve_query(tmp_path,cfg)['attempted_calls']==3
    with pytest.raises(Paused):evaluate.reserve_query(tmp_path,cfg)
    assert common.read_json(tmp_path/'teacher_query_ledger.json')['attempted_calls']==3
    assert (tmp_path/'BUDGET_EXHAUSTED.json').exists()

def test_teacher_attempt_cap_cannot_be_expanded_on_resume(tmp_path):
    evaluate.reserve_query(tmp_path,{'max_teacher_calls':3})
    with pytest.raises(ValueError,match='cap drift'):evaluate.reserve_query(tmp_path,{'max_teacher_calls':4})
