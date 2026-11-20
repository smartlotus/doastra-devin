from pathlib import Path
import pytest
from manipulation_lab import horizon_runtime as h, placement_results, operator, storage, telemetry, runtime
from test_horizon_runtime import operation


def test_p02_frozen_budget_and_all_four_model_conditions():
    p = h.load_plan(h.PLACEMENT_PLAN_PATH, verify_models=True)
    assert len(p['units']) == 13 and len(p['initial_states']) == 10
    assert sum(u['episode_cap'] for u in p['units']) == 130
    assert sum(u['active_cap_seconds'] for u in p['units']) == 3000
    assert h.resource_policy(p)['required_free_mib'] == 1208


def test_p02_worker_cap_and_exact_plan_stop_scope(operation, monkeypatch):
    op, active = operation
    p = {'schema': 'cubeplace-placement-plan-v1', 'active_cap_seconds': 3600}
    monkeypatch.setattr(h, 'verify_request', lambda v: {'kind': 'cubeplace_placement', 'plan': p})
    storage.write_json(active, {'operation': str(op)})
    storage.write_json(op / 'cubeplace_budget.json', {'session_seconds': 12.})
    def dispatch(operation, plan):
        import os
        assert os.environ['MANIPULATION_LAB_HORIZON_PLAN'] == str(h.PLACEMENT_PLAN_PATH)
        assert os.environ['MANIPULATION_LAB_STOP'] == str(op / 'STOP')
        telemetry.progress(op, 'P02', 'PAUSED', 0, 13)
    monkeypatch.setattr(h, 'dispatch', dispatch)
    assert h.worker(op)['status'] == 'PAUSED'
    ledger = storage.read_json(op / 'cubeplace_budget.json')
    assert ledger['cap_seconds'] == 3600 and ledger['session_seconds'] >= 12.
    assert not active.exists()


def test_p02_dispatch_routes_complete_export_and_skips_committed(operation, monkeypatch):
    op, _ = operation
    plan = {'schema': 'cubeplace-placement-plan-v1', 'stage_label': 'P02', 'active_cap_seconds': 3600,
            'units': [{'id': 'one', 'run': 'one', 'active_cap_seconds': 20}]}
    monkeypatch.setattr(h, 'verify_request', lambda p: {})
    monkeypatch.setattr(h, 'should_stop', lambda p: False)
    monkeypatch.setattr(h, 'disk_admission', lambda p: 1000)
    monkeypatch.setattr(h, 'verify_unit', lambda u: {})
    storage.write_json(op / 'cubeplace_budget.json', {'session_seconds': 1.})
    calls = []
    def execute(u, p):
        calls.append(u['id']); telemetry.progress(h.ROOT / u['run'], 'evaluate', 'COMPLETE', 10, 10)
    monkeypatch.setattr(h, 'execute_unit', execute)
    monkeypatch.setattr(placement_results, 'analyze', lambda p: {'fixture': True})
    monkeypatch.setattr(placement_results, 'write_results', lambda *a: {})
    h.dispatch(op, plan); h.dispatch(op, plan)
    assert calls == ['one'] and telemetry.read_progress(op)['budget_seconds'] == 3600


def test_p02_observer_is_read_only_and_action_kind_must_match():
    for action in ('preview', 'monitor', 'status'):
        assert runtime.is_observer(['python', '-m', 'manipulation_lab', 'placement-control', action])
    assert not runtime.is_observer(['python', '-m', 'manipulation_lab', 'placement-control', 'launch', '--execute'])


def test_p2_committed_head_promotes_stale_training_progress_and_reaches_eval(operation, monkeypatch):
    op, _ = operation
    head = {'id': 'head', 'run': 'head', 'kind': 'residual_training', 'model': 'B_886102',
            'active_cap_seconds': 600, 'episode_cap': 0}
    arm = {'id': 'arm', 'run': 'arm', 'kind': 'evaluation', 'model': 'B_886102',
           'active_cap_seconds': 600, 'episode_cap': 2, 'execution_steps': 4,
           'terminal_residual': 'head'}
    plan = {'schema': 'cubeplace-residual-plan-v1', 'stage_label': 'P2', 'active_cap_seconds': 1200,
            'units': [head, arm]}
    monkeypatch.setattr(h, 'verify_request', lambda _: {})
    monkeypatch.setattr(h, 'should_stop', lambda _: False)
    monkeypatch.setattr(h, 'disk_admission', lambda _: 1000)
    storage.write_json(op / 'cubeplace_budget.json', {'session_seconds': 5.})
    storage.write_json(h.ROOT / 'head' / 'progress.json', {'status': 'RUNNING', 'done': 1000, 'total': 1000,
                       'elapsed_seconds': 120., 'updated_at': 1.})
    calls = []
    def execute(unit, _):
        calls.append(unit['id'])
        if unit['kind'] == 'residual_training':
            return {'complete': True, 'updates_run': 1000, 'updates_requested': 1000,
                    'elapsed_seconds': 120.}
        telemetry.progress(h.ROOT / unit['run'], 'evaluate', 'COMPLETE', 2, 2)
        return {'complete': True}
    monkeypatch.setattr(h, 'execute_unit', execute)
    monkeypatch.setattr(h, 'verify_unit', lambda _: {})
    fake_results = type('FakeResults', (), {'analyze': staticmethod(lambda _: {'fixture': True}),
                                             'write_results': staticmethod(lambda *args: None)})
    monkeypatch.setattr(h, 'results_module', lambda _: fake_results)
    h.dispatch(op, plan)
    assert calls == ['head', 'arm']
    assert telemetry.read_progress(h.ROOT / 'head')['status'] == 'COMPLETE'
    assert telemetry.read_progress(op)['status'] == 'COMPLETE'
