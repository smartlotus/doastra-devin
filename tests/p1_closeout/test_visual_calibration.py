import numpy as np
import pytest
from research.visual_calibration.evaluate import HealthyServer

class Inner:
    calls=0
    def chunk(self,window):self.calls+=1;return np.ones((6,2))
    def synchronize(self):pass

def window(black=False):
    a=np.zeros((16,16,3),dtype='uint8') if black else np.arange(768,dtype='uint8').reshape(16,16,3)
    return [{'cam_top':a,'cam_side':a} for _ in range(2)]

def test_black_camera_never_reaches_policy():
    inner=Inner();server=HealthyServer(inner,{'min_std_uint8':1.,'max_zero_fraction':.99})
    with pytest.raises(ValueError,match='camera health'):server.chunk(window(True))
    assert inner.calls==0

def test_camera_receipts_and_episode_boundary():
    inner=Inner();server=HealthyServer(inner,{'min_std_uint8':1.,'max_zero_fraction':.99})
    assert server.chunk(window()).shape==(6,2) and len(server.observations)==1
    assert all(v['healthy'] for frame in server.observations[0] for v in frame.values())
    server.begin_episode();assert server.observations==[]
