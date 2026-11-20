import numpy as np
from research.masked_terminal import config

def test_masked_decision_requires_masked_only_gain_without_full_only_gain():
    cfg={'models':['control_6101','candidate_6101','control_6102','candidate_6102'],'seeds':[6101,6102], 'reading_rules':{'masked_terminal_local_signal':'x','masked_terminal_gain_not_established':'y'}}
    rows=[{'model':m,'valid':True,'camera_health_all_valid':True,'success':m.startswith('candidate'),'late_state_sha256':'s','late_camera_sha256':['c']} for m in cfg['models']]
    assert config.decide(cfg,rows)['reading']=='masked_terminal_local_signal'
    rows[0]['success']=True;rows[1]['success']=False;assert config.decide(cfg,rows)['reading']=='masked_terminal_gain_not_established'
