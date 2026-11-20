import pytest
from research.terminal_development import config,runner

def test_validity_model_independent_and_rejects_near_solved_or_contact():
    assert runner.valid_initial({'dxy':.03,'yaw_error_deg':10},False)
    assert not runner.valid_initial({'dxy':.014,'yaw_error_deg':10},False)
    assert not runner.valid_initial({'dxy':.03,'yaw_error_deg':4},False)
    assert not runner.valid_initial({'dxy':.03,'yaw_error_deg':10},True)

def fixtures():
    cfg={'models':['control_6101','candidate_6101','control_6102','candidate_6102'],'seeds':[6101,6102],
        'pool':{'count':20},'gate':{'minimum_control_successes':4},
        'reading_rules':{k:k for k in ('baseline_unqualified','development_terminal_transfer_signal','no_terminal_transfer_signal')}}
    summary={m:{'count':20,'successes':8,'invalid':0} for m in cfg['models']}
    effects={str(s):{'paired_bootstrap_95_percent_interval_pp':[5,20]} for s in cfg['seeds']}
    return cfg,summary,effects

def test_both_seed_lower_bounds_and_qualified_controls_required():
    cfg,summary,effects=fixtures()
    assert config.decide(cfg,summary,effects)['reading']=='development_terminal_transfer_signal'
    effects['6102']['paired_bootstrap_95_percent_interval_pp']=[0,20]
    assert config.decide(cfg,summary,effects)['reading']=='no_terminal_transfer_signal'
    summary['control_6101']['successes']=3
    assert config.decide(cfg,summary,effects)['reading']=='baseline_unqualified'

def test_incomplete_matrix_is_technical_not_policy_outcome():
    cfg,summary,effects=fixtures();summary['candidate_6102']['count']=19
    with pytest.raises(ValueError,match='complete valid'):config.decide(cfg,summary,effects)
