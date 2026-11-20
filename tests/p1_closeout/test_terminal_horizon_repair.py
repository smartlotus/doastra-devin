import numpy as np
from research.terminal_horizon_repair.evaluation import CheckedServer

class Inner:
    calls = 0
    def chunk(self, window):
        self.calls += 1
        return np.full((6, 2), 999., dtype=np.float32)

def test_every_executed_prefix_action_is_original_and_queries_start_at_600():
    source={'action_xy': np.arange(2012, dtype=np.float32).reshape(-1, 2)}
    image=np.arange(27, dtype=np.uint8).reshape(3,3,3)
    frames=[{'cam_top':image,'cam_side':image}]*2
    inner=Inner(); server=CheckedServer(inner, {'min_std_uint8':1,'max_zero_fraction':.99}, source)
    executed=np.concatenate([server.chunk(frames)[:5] for _ in range(120)])
    assert np.array_equal(executed, source['action_xy'][:600])
    assert inner.calls == 0
    assert np.all(server.chunk(frames) == 999)
    assert inner.calls == 1

