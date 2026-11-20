"""The plan-D query transaction, executed-action recording and scoped stage chain."""
import time
from types import SimpleNamespace
import numpy as np

from research.skill_recovery import common, relabel, rollout
from research.deployment_efficiency import g05_teacher_cache
from research.fte_followup import d_cycle


class Budget:
    def __init__(self):
        self.state = {'spent_seconds': 0.}
        self.labels = []
    clock = staticmethod(time.monotonic)
    def exhausted(self):
        return False
    def charge(self, label, seconds):
        self.state['spent_seconds'] += seconds
        self.labels.append(label)


def test_in_situ_query_preserves_observation_and_commits_actual_actions(tmp_path, monkeypatch):
    from spatial import backend as backend_module
    class Teacher:
        def __init__(self, *args, **kwargs):
            pass
        def load(self):
            pass
        def close(self):
            pass
        def chunk(self, frames, seed):
            assert len(frames) == 2
            frames[0]['cam_top'][:] = 99  # processor mutation must stay private
            return np.arange(32, dtype=np.float32).reshape(16, 2) / 1000.
    monkeypatch.setattr(g05_teacher_cache, 'TeacherChunkServer', Teacher)
    monkeypatch.setattr(relabel, 'load_teacher_protocol', lambda: {})
    monkeypatch.setattr(rollout, 'build_server', lambda *a, **k: object())
    monkeypatch.setattr(backend_module, 'RealBackend', lambda device: SimpleNamespace(close=lambda: None))
    observations = []
    def trajectory(backend, server, **kwargs):
        window = [{'cam_top':np.zeros((4,4,3),dtype=np.uint8),
                   'cam_side':np.zeros((4,4,3),dtype=np.uint8),
                   **{name:0. for name in common.STATE_NAMES}} for _ in range(2)]
        observations.append(window)
        kwargs['on_replan']({'step':0,'window':window,'chunk':np.zeros((6,2)),
                            'truth':{'dxy':.05,'yaw_error_deg':20.},
                            'contact_now':False,'had_contact':False})
        return {'student':'fte6','success':False,'initial_success':False,
                'reset_seed':kwargs['reset_seed'],'condition':kwargs['condition']['id']}, {
                   'action_xy':np.full((6,2),.01),'replan_steps':np.array([0])}
    monkeypatch.setattr(rollout, 'trajectory', trajectory)
    budget = Budget()
    receipt = relabel.collect(run=tmp_path/'labels',student='fte6',
        fte6_config={},fte6_checkpoint='stub',episodes=2,queries_per_episode=1,
        queries_total=2,budget=budget,device='cpu')
    assert receipt['query_attempts'] == receipt['label_valid_queries'] == 2
    assert all(np.all(frame['cam_top']==0) for window in observations for frame in window)
    rows = []
    for path in (tmp_path/'labels/units/relabel').glob('*.json'):
        record = common.read_json(path)
        saved = common.episode_unit(tmp_path/'labels','relabel',record['key'])
        assert 'trajectory__action_xy' in saved[1]
        rows.extend(saved[0]['queries'])
    assert [row['query_index'] for row in sorted(rows,key=lambda r:r['query_index'])] == [0,1]
    assert all(row['query_file_sha256'] for row in rows)
    assert budget.labels.count('relabel-query') == 2
    assert receipt['recovery_effect'] is None
    with np.load(tmp_path/'labels/correction_0000.npz') as saved:
        assert np.array_equal(saved['label'], np.arange(32,dtype=np.float32).reshape(16,2)[1:7]/1000.)


def test_d_cycle_dispatches_only_queries_matched_training_and_eval(tmp_path, monkeypatch):
    calls = []
    label = tmp_path/'labels'
    correction = tmp_path/'correction'
    monkeypatch.setattr(d_cycle,'LABEL_RUN',label)
    monkeypatch.setattr(d_cycle,'CORRECTION_RUN',correction)
    common.write_json(label/'RELABEL_RECEIPT.json',{'label_valid_queries':2})
    class Cycle:
        run_dir = tmp_path/'d'
        note = 'user-authorized-plan-D'
        state = {}
        def save(self):
            pass
        def stage(self,name,module,args,run,receipt):
            calls.append((name,module))
            return True
        def correction_eval(self):
            calls.append(('correction_dev','eval'))
            return True
    d_cycle.run_d(Cycle())
    assert [name for name,_ in calls] == ['in_situ_queries','correction_cache','correction_train','correction_dev']
    assert Cycle.state['status']=='D_PLAN_FLOW_COMPLETE'
    assert not any('replication' in module or 'truth' in module for _,module in calls)
