import numpy as np
import pytest
from research.perception_lifecycle import config,probe

def test_bound_release_order_and_no_double_free():
    events=[]
    class GL:
        def make_current(self):events.append('own_gl_current')
    class MJR:
        def free(self):events.append('free_own_mjr')
    class Renderer:
        _gl_context=GL();_mjr_context=MJR()
    class Env:renderer=Renderer()
    class Backend:
        env=Env()
        def close(self):
            assert self.env.renderer._mjr_context is None
            events.append('native_backend_close')
    probe.bound_release(Backend())
    assert events==['own_gl_current','free_own_mjr','native_backend_close']

def test_camera_health_refuses_black_and_accepts_content():
    t={'min_std_uint8':1.,'max_zero_fraction':.99}
    assert not probe.camera_stats(np.zeros((16,16,3),dtype='uint8'),t)['healthy']
    assert probe.camera_stats(np.arange(768,dtype='uint8').reshape(16,16,3),t)['healthy']

def results(native_bad=True):
    cfg={'resets':[{'seed':s,'initial_state_sha256':str(s)} for s in range(3)],'reading_rules':{k:k for k in ('lifecycle_corruption_reproduced','not_reproduced','unresolved')}}
    matrix={a:{'rows':[{'phase':p,'reset_seed':s,'physical_sha256':str(s),'healthy':not (native_bad and a=='native_close' and p=='auxiliary_closed')} for p in config.PHASES for s in range(3)]} for a in config.ARMS}
    return cfg,matrix

def test_registered_lifecycle_pattern_and_null():
    cfg,rows=results();assert config.decide(cfg,rows)['reading']=='lifecycle_corruption_reproduced'
    cfg,rows=results(False);assert config.decide(cfg,rows)['reading']=='not_reproduced'

def test_physical_drift_is_not_a_positive_result():
    cfg,rows=results();rows['bound_release']['rows'][0]['physical_sha256']='wrong'
    assert config.decide(cfg,rows)['reading']=='unresolved'

def test_missing_observation_refused():
    cfg,rows=results();rows['native_close']['rows'].pop()
    with pytest.raises(ValueError,match='incomplete'):config.decide(cfg,rows)
