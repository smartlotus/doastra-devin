from copy import deepcopy
import numpy as np
import pytest
from research.known_endgame import config,compute
from research.skill_recovery import common
from research.baseline_stability import training as base
from research.late_supervision.training import state_digest
from test_late_supervision import fixture
from research.p1_closeout.runtime import Paused

def test_same_source_optimizer_and_exact_resumed_endpoint_with_fit_metrics(tmp_path):
    cfg,dense,late=fixture(tmp_path);cfg['action_stats']=str(tmp_path/'stats.json')
    common.write_json(cfg['action_stats'],{'action':{'min':[-1,-1],'max':[1,1]}})
    with pytest.raises(Paused):compute.train(cfg,tmp_path/'paused',6101,'candidate',device='cpu',pool=dense,late_pool=late,pause_after=4)
    result=compute.train(cfg,tmp_path/'paused',6101,'candidate',device='cpu',pool=dense,late_pool=late)
    compute.train(cfg,tmp_path/'full',6101,'candidate',device='cpu',pool=dense,late_pool=late)
    a,_=base.load_checkpoint(tmp_path/'paused');b,_=base.load_checkpoint(tmp_path/'full')
    assert state_digest(a['head'])==state_digest(b['head']) and state_digest(a['optimizer'])==state_digest(b['optimizer'])
    assert result['source_fit']['coordinate_mae_mm']>0 and result['endpoint_fit']['scope']=='source-window fit only'

def test_local_learning_rule_requires_both_candidates_and_retains_control_success():
    models=['control_6101','candidate_6101','control_6102','candidate_6102'];cfg={'models':models,'seeds':[6101,6102],'reading_rules':{s:s for s in ('known_endgame_learning_signal','local_gain_not_established')}}
    rows=[{'model':m,'valid':True,'camera_health_all_valid':True,'success':m.startswith('candidate'),'late_state_sha256':'paired','late_camera_sha256':['same']} for m in models]
    assert config.decide(cfg,rows)['reading']=='known_endgame_learning_signal'
    rows[0]['success']=True;assert config.decide(cfg,rows)['reading']=='local_gain_not_established'
    rows[-1]['late_camera_sha256']=['different']
    with pytest.raises(ValueError):config.decide(cfg,rows)

def test_reused_feature_binding_rejects_normalization_mismatch(tmp_path):
    cache=tmp_path/'cache';path=tmp_path/'input.npz';raw=np.ones((6,2),dtype=np.float32)
    common.atomic_npz(path,label=raw);sha=common.sha256_file(path)
    common.episode_unit(cache,'features','1',row={'query_sha256':sha},arrays={'z':np.ones(5,dtype=np.float32),'label':raw})
    stats=tmp_path/'stats.json';common.write_json(stats,{'action':{'min':[0,0],'max':[2,2]}})
    cfg={'digest':'reuse-fixture','feature_dim':5,'caps_hours':{'features':1},'action_stats':str(stats),'cached_features':str(cache),
        'queries':[{'attempt':1,'path':str(path),'sha256':sha,'reset_seed':7}]}
    with pytest.raises(ValueError,match='normalization'):compute.features(cfg,tmp_path/'features')
    common.episode_unit(cache,'features','1',row={'query_sha256':sha},arrays={'z':np.ones(5,dtype=np.float32),'label':np.zeros((6,2),dtype=np.float32)})
    assert compute.features(cfg,tmp_path/'features')['samples']==1
