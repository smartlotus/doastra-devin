"""Pure comparisons and fake operations only; no native imports or simulation."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest


SOURCE = Path(__file__).resolve().parents[2]/'research/ab_a_next/capture_compatibility_worker.py'
SPEC = importlib.util.spec_from_file_location('capture_compatibility_worker_test', SOURCE)
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


def ledger(tmp_path, stopped=lambda: False, deadline=None):
    return worker.OperationLedger(tmp_path, 'test', 'a'*64,
        time.monotonic()+10 if deadline is None else deadline, stopped, caps={'resets': 2, 'forwards': 1})


def test_rgb_metrics_avoid_unsigned_subtraction_and_count_pixels():
    original = np.array([[[255, 0, 10], [0, 0, 0]]], dtype=np.uint8)
    candidate = np.array([[[0, 1, 10], [0, 0, 0]]], dtype=np.uint8)
    row = worker.compare_array(original, candidate)
    assert row['max_abs_error'] == 255
    assert row['per_channel_max_abs_error'] == [255, 1, 0]
    assert row['mae'] == pytest.approx(256/6)
    assert row['rmse'] == pytest.approx(((255**2+1)/6)**.5)
    assert row['differing_pixel_fraction'] == .5
    assert not row['exact_byte_equal']
    assert 'threshold' not in row


def test_exact_bytes_and_numeric_scalar_distinct():
    row = worker.compare_array(np.array(0., dtype=np.float64), np.array(-0., dtype=np.float64))
    assert row['exact_numeric_equal']
    assert not row['exact_byte_equal']
    assert row['max_abs_error'] == 0
    equal = worker.compare_array(np.zeros((2, 2, 3), dtype=np.uint8), np.zeros((2, 2, 3), dtype=np.uint8))
    assert equal['exact_byte_equal'] and equal['differing_pixel_fraction'] == 0


def test_nonfinite_and_wrong_shape_fail():
    with pytest.raises(ValueError, match='Nonfinite'):
        worker.compare_array(np.array(float('nan')), np.array(0.))
    with pytest.raises(ValueError, match='shape'):
        worker.compare_array(np.zeros((2, 2, 3)), np.zeros((3, 2, 3)))


def test_intent_persisted_before_call_and_success_commits(tmp_path):
    budget = ledger(tmp_path)
    def operation():
        disk = json.loads((tmp_path/'OPERATION_LEDGER.json').read_bytes())
        assert disk['reserved']['resets'] == 1 and disk['committed']['resets'] == 0
        assert disk['pending']['1']['kind'] == 'resets'
        return 7
    assert budget.call('resets', operation) == 7
    assert not budget.pending and budget.committed['resets'] == 1
    assert [json.loads(line)['event'] for line in (tmp_path/'OPERATIONS.jsonl').read_text().splitlines()] == ['INTENT', 'COMMIT']


def test_failed_native_call_retains_uncertain_pending_and_cannot_replay(tmp_path):
    budget = ledger(tmp_path)
    def failure():
        raise RuntimeError('native uncertain')
    with pytest.raises(RuntimeError):
        budget.call('resets', failure)
    disk = json.loads((tmp_path/'OPERATION_LEDGER.json').read_bytes())
    assert disk['reserved']['resets'] == 1 and disk['committed']['resets'] == 0
    assert disk['pending'] and disk['failed']
    with pytest.raises(ValueError, match='earlier'):
        budget.call('forwards', lambda: pytest.fail('must not invoke'))


def test_nested_intents_preserve_parent_pending(tmp_path):
    budget = ledger(tmp_path)
    budget.call('resets', lambda: budget.call('forwards', lambda: None))
    assert budget.reserved == budget.committed == {'resets': 1, 'forwards': 1}
    assert not budget.pending
    events = [json.loads(line) for line in (tmp_path/'OPERATIONS.jsonl').read_text().splitlines()]
    assert [(row['event'], row['id']) for row in events] == [('INTENT', '1'), ('INTENT', '2'), ('COMMIT', '2'), ('COMMIT', '1')]


@pytest.mark.parametrize('kind', ['stop', 'deadline', 'cap'])
def test_stop_deadline_and_caps_before_side_effect(tmp_path, kind):
    budget = ledger(tmp_path, stopped=lambda: kind == 'stop', deadline=0 if kind == 'deadline' else None)
    if kind == 'cap':
        budget.call('forwards', lambda: None)
    before = dict(budget.reserved)
    with pytest.raises(ValueError):
        budget.call('forwards', lambda: pytest.fail('blocked operation ran'))
    assert budget.reserved == before and not budget.pending


def test_unrelated_stop_does_not_stop_target_and_global_does(tmp_path):
    root = tmp_path/'controls'; root.mkdir()
    spec = {'stop_root': str(root), 'run_id': 'owned'}
    (root/'STOP.json').write_text(json.dumps({'run_id': 'other'}))
    assert not worker.stopped(spec, tmp_path)
    (root/'STOP.json').write_text(json.dumps({'run_id': 'owned'}))
    assert worker.stopped(spec, tmp_path)


def cohort(name, base):
    return dict(name=name, npz={'name': name+'.npz'}, observation_manifest={'document': dict(count=25,
        manifest=[{'reset_seed': seed, 'observation_id': f'reset_{seed}_frame_0000'} for seed in range(base, base+25)])})


def test_exact_manifest_order_binding_and_unique_seeds():
    cohorts = [cohort('G03', 100), cohort('G04', 200)]
    worker.validate_manifest(cohorts)
    with pytest.raises(ValueError):
        worker.validate_manifest(list(reversed(cohorts)))
    cohorts[1]['observation_manifest']['document']['manifest'][0]['reset_seed'] = 100
    with pytest.raises(ValueError):
        worker.validate_manifest(cohorts)


def test_backend_compiles_unchanged_reset_only_without_module_import():
    source = '''import definitely_missing_native_module
class RealBackend:
    def __init__(self):
        raise AssertionError("must never construct backend")
    def reset(self, condition, seed):
        return self.env.reset(seed=seed), condition
'''
    fn, digest = worker.backend_reset(source)
    class Environment:
        def reset(self, seed):
            return seed
    from types import SimpleNamespace
    assert fn(SimpleNamespace(env=Environment()), {'kind': 'home'}, 12) == (12, {'kind': 'home'})
    assert len(digest) == 64


def test_no_runtime_import_at_module_scope():
    tree = ast.parse(SOURCE.read_text())
    imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    names = [alias.name for node in imports for alias in node.names]
    assert not {'numpy', 'mujoco', 'torch', 'OpenGL'} & set(names)


def test_invalid_manifest_fails_before_native_import(tmp_path, monkeypatch):
    monkeypatch.setattr(worker.Path, 'cwd', classmethod(lambda cls: Path('/kaggle/working')))
    spec = dict(run_id='test', binding='a'*64, deadline_monotonic=time.monotonic()+10,
                stop_root=str(tmp_path), cohorts=[])
    with pytest.raises(ValueError, match='cohorts'):
        worker.execute({'spec': spec}, tmp_path)
    assert not (tmp_path/'capture_compatibility').exists()


def test_native_proxy_leaves_original_module_untouched(tmp_path):
    from types import SimpleNamespace
    original = lambda: 'original'
    native = SimpleNamespace(mj_step=original, mjtObj=object())
    proxy = worker.native_proxy(native, ledger(tmp_path))
    assert native.mj_step is original
    with pytest.raises(ValueError, match='forbidden'):
        proxy.mj_step()
