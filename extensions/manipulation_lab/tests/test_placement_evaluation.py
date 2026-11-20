"""Use the existing evaluator fixture and actual FK trace validator."""
import numpy as np
import pytest
from test_horizon_execution import evaluator, FixtureEnv
from manipulation_lab import evaluation, storage
from manipulation_lab.placement_feedback import DEFAULTS


@pytest.mark.parametrize('mode', ['baseline', 'hold', 'align'])
def test_feedback_trace_provenance_and_complete_commit(evaluator, mode):
    root, cp = evaluator
    run = root / '.runtime/evaluation/p02'
    r = evaluation.evaluate(run, cp, [910000], execution_steps=4, max_seconds=20,
                            placement_feedback={'mode': mode, **DEFAULTS})
    assert r['complete']
    receipt = storage.read_json(run / 'episodes/000/episode.json')
    assert receipt['source'] == ('student_act' if mode == 'baseline' else 'student_act_with_analytical_feedback')
    assert receipt['feedback_overrides'] == 0
    with np.load(run / 'episodes/000/trace.npz') as blob:
        assert blob['proposed_action'].shape == (5, 4)
        assert blob['feedback_ee_xy'].shape == (5, 2)
    with pytest.raises(ValueError, match='identity drift'):
        evaluation.evaluate(run, cp, [910000], execution_steps=4, max_seconds=20, resume=True,
            placement_feedback={'mode': 'hold' if mode != 'hold' else 'align', **DEFAULTS})


def test_no_committed_outcome_on_feedback_pause(evaluator, monkeypatch):
    root, cp = evaluator
    run = root / '.runtime/evaluation/p02_pause'
    monkeypatch.setattr(evaluation, 'should_stop', lambda *a, **k: bool(FixtureEnv.instances and FixtureEnv.instances[-1].step_count >= 2))
    r = evaluation.evaluate(run, cp, [910000], execution_steps=4, max_seconds=20, placement_feedback={'mode': 'align', **DEFAULTS})
    assert r['completed'] == 0
    with np.load(run / 'budget_partial_000.npz') as blob:
        assert len(blob['feedback_override']) == 2
