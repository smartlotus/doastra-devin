import numpy as np
import pytest
from research.late_reachability import config,evaluate

def test_late_reading_requires_two_exclusive_wins_and_full_pairing():
    cfg={'selection':[{'seed':s} for s in range(3)],'arms':['student','teacher'],'reading_rules':{x:x for x in ('late_reference_signal','late_recovery_not_established')}}
    rows=[{'reset_seed':s,'arm':arm,'valid':True,'success':arm=='teacher' and s<2,'late_state_sha256':str(s),'late_camera_sha256':[str(s)]} for s in range(3) for arm in cfg['arms']]
    assert config.decide(cfg,rows)['reading']=='late_reference_signal'
    rows[0]['success']=True
    assert config.decide(cfg,rows)['reading']=='late_recovery_not_established'
    rows[-1]['late_state_sha256']='wrong'
    with pytest.raises(ValueError):config.decide(cfg,rows)
    with pytest.raises(ValueError):config.decide(cfg,rows[:-1])

def test_prefix_is_replayed_and_teacher_calls_only_charge_tail(tmp_path):
    class Provider:
        calls=0
        def chunk(self,window):
            self.calls+=1;window[0]['cam_top'][:]=0;return np.zeros((6,2))
        def synchronize(self):pass
    inner=Provider();cfg={'prefix_steps':12,'camera_health':{'min_std_uint8':1.,'max_zero_fraction':.99},'max_teacher_calls':1}
    source={'action_xy':np.arange(24).reshape(12,2)}
    server=evaluate.ReplayThen(cfg,source,'teacher',inner,tmp_path)
    image=np.arange(768,dtype=np.uint8).reshape(16,16,3);window=[{'cam_top':image.copy(),'cam_side':image.copy()} for _ in range(2)]
    assert np.array_equal(server.chunk(window),source['action_xy'][:6])
    assert np.array_equal(server.chunk(window),source['action_xy'][6:12])
    assert inner.calls==0
    server.chunk(window)
    assert inner.calls==1 and np.array_equal(window[0]['cam_top'],image)
    from research.p1_closeout.runtime import Paused
    with pytest.raises(Paused):server.chunk(window)

def test_black_camera_rejects_before_prefix_or_policy(tmp_path):
    cfg={'prefix_steps':6,'camera_health':{'min_std_uint8':1.,'max_zero_fraction':.99}}
    server=evaluate.ReplayThen(cfg,{'action_xy':np.ones((6,2))},'student',None,tmp_path)
    with pytest.raises(ValueError):server.chunk([{'cam_top':np.zeros((4,4,3),dtype=np.uint8),'cam_side':np.zeros((4,4,3),dtype=np.uint8)}]*2)
