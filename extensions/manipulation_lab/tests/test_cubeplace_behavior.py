import numpy as np
from manipulation_lab.cubeplace_behavior import trajectory_metrics
from manipulation_lab.specs import TaskSpec


def test_lift_is_not_complete_placement():
    count = 3
    pose = np.tile([.24, 0., .08, 1., 0., 0., 0.], (count, 1))
    blob = {'action': np.zeros((2, 4)), 'object_pose': pose, 'goal_pose': pose.copy(), 'ee_pose': pose.copy(),
            'fixed_contact': np.ones(count, dtype=bool), 'moving_contact': np.ones(count, dtype=bool),
            'table_contact': np.zeros(count, dtype=bool), 'jaw_open': np.zeros(count, dtype=bool),
            'linear_speed': np.zeros(count), 'angular_speed': np.zeros(count)}
    result = trajectory_metrics(blob, TaskSpec())
    assert result['effective_lift']
    assert not result['complete_success']
    assert not result['released_after_lift']


def test_stage_figure_and_stable_cases_are_exported(tmp_path, monkeypatch):
    from manipulation_lab import storage
    from manipulation_lab.cubeplace_behavior import write_behavior_figure
    monkeypatch.setattr(storage, 'inside', lambda p: p)
    fields = ('recorded_double_contact', 'effective_lift', 'near_goal_after_lift', 'released_after_lift', 'complete_success')
    result = {'eligible': 1, 'stage_counts': {k: 0 for k in fields},
              'episodes': [{'index': 0, 'seed': 1, 'complete_success': False, 'effective_lift': False,
                            'trace_path': 'fixture/trace.npz', 'trace_sha256': 'fixture'}]}
    write_behavior_figure(tmp_path, {'A_886101': result})
    assert (tmp_path / 'BEHAVIOR_STAGES.png').stat().st_size > 1000
    import json
    cases = json.loads((tmp_path / 'REPRESENTATIVE_CASES.json').read_text())
    assert cases['cases']['A_886101'][0]['category'] == 'no_lift'
    assert cases['cases']['A_886101'][0]['trace_path'] == 'fixture/trace.npz'
    assert cases['cases']['A_886101'][0]['trace_sha256'] == 'fixture'
