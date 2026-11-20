"""Changed queue semantics and evaluator commit boundaries, with no research outcomes."""
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from manipulation_lab import evaluation, env, storage, runtime, telemetry
from manipulation_lab.learning import TrainSpec, model
from manipulation_lab.specs import TaskSpec, Truth, SuccessTracker


def test_actual_act_queue_replans_and_preserves_parameter_shapes(monkeypatch):
    import torch
    spec = TrainSpec(device='cpu', chunk_size=16, action_steps=4, dim_model=128, encoder_layers=2,
                     task_reference='goal_position_v1', control_memory='executed_target_v1')
    p4 = model(spec, 128)
    p1 = model(replace(spec, action_steps=1), 128)
    p1.load_state_dict(p4.state_dict())
    assert p4.config.input_features['observation.state'].shape == (11,)
    assert p1.config.chunk_size == p4.config.chunk_size == 16
    for k, v in p4.state_dict().items():
        assert torch.equal(v, p1.state_dict()[k])
    for policy, expected in [(p4, [0, 1, 2, 3, 40, 41, 42, 43]), (p1, [0, 10, 20, 30, 40, 50, 60, 70])]:
        queried = []
        def predict(batch):
            t = batch['tick']
            queried.append(t)
            return torch.arange(16).float().reshape(1, 16, 1).expand(1, 16, 4) + t * 10
        monkeypatch.setattr(policy, 'predict_action_chunk', predict)
        policy.reset()
        values = [policy.select_action({'tick': t})[0, 0].item() for t in range(8)]
        assert values == expected
        assert len(queried) == (2 if policy is p4 else 8)


class FixtureEnv:
    pause_at = None
    instances = []
    def __init__(self, spec, render):
        self.spec = spec
        self.tracker = SuccessTracker(spec)
        self.step_count = 0
        self.target = np.array([.22, -.04, .09])
        self.model = SimpleNamespace(body_pos=np.array([[.24, .065, .012]]))
        self.goal_body = 0
        type(self).instances.append(self)
    def __enter__(self):
        return self
    def __exit__(self, *_):
        pass
    def reset(self, seed):
        self.seed = seed
        return self.observation()
    def observation(self):
        return {'observation.state': np.zeros(6, dtype=np.float32),
                **{f'observation.images.{cam}': np.zeros((128, 128, 3), dtype=np.uint8) for cam in ('cam_top', 'cam_side')}}
    def truth(self):
        return Truth((.24, 0, .012, 1, 0, 0, 0), (.24, .065, .012, 1, 0, 0, 0),
                     (*self.target, 1, 0, 0, 0), 0., 0., False, False, True, True)
    def step(self, action):
        self.target += np.asarray(action[:3]) * self.spec.max_delta
        self.step_count += 1
        self.tracker.update(self.truth())
        return self.observation(), 0., False, False, {}


class FixturePolicy:
    instances = []
    def __init__(self, spec):
        self.spec = spec
        self.inputs = []
        type(self).instances.append(self)
    def load_state_dict(self, _):
        pass
    def eval(self):
        pass
    def reset(self):
        self.queue = deque()
    def select_action(self, batch):
        import torch
        self.inputs.append(batch['observation.state'].numpy().copy())
        if not self.queue:
            self.queue.extend([torch.tensor([[2., 0., 0., 1.]])] * self.spec.action_steps)
        return self.queue.popleft()


@pytest.fixture
def evaluator(tmp_path, monkeypatch):
    for module in (evaluation, storage, telemetry):
        monkeypatch.setattr(module, 'inside', lambda p: Path(p))
    monkeypatch.setattr(evaluation, 'ROOT', tmp_path)
    cp = tmp_path / 'checkpoint'
    cp.mkdir()
    (cp / 'state.pt').write_bytes(b'fixture')
    (cp / 'checkpoint.json').write_text('{}')
    spec = TaskSpec(max_steps=5)
    ts = TrainSpec(device='cpu', chunk_size=16, action_steps=4, task_reference='goal_position_v1', control_memory='executed_target_v1')
    state = {'task_spec': spec.to_dict(), 'train_spec': ts.__dict__, 'model': {}, 'dataset': 'fixture', 'identity': 'fixture',
             'step': 10000, 'stats': {'observation.state': {'mean': [0.] * 6, 'std': [1.] * 6},
                                      'action': {'mean': [0.] * 4, 'std': [1.] * 4}}}
    monkeypatch.setattr(evaluation, 'load_checkpoint', lambda p: state)
    monkeypatch.setattr(evaluation, 'verify_dataset', lambda *a, **k: {'attempts': [], 'task_contract': {'environment': 'env'}})
    original_hash = evaluation.file_hash
    monkeypatch.setattr(evaluation, 'file_hash', lambda p: 'env' if Path(p).name == 'env.py' else original_hash(p))
    monkeypatch.setattr(evaluation, 'runtime_identity', lambda: {})
    monkeypatch.setattr(evaluation, 'require_dedicated_gpu', lambda d: {})
    monkeypatch.setattr(evaluation, 'identity', lambda s, r: {'spec': s.to_dict(), 'render': r, 'files': {}})
    def archive(run, _):
        (run / 'source.zip').write_bytes(b'sources')
        return original_hash(run / 'source.zip')
    monkeypatch.setattr(evaluation, 'archive_sources', archive)
    monkeypatch.setattr(evaluation, 'RunLock', lambda r: __import__('contextlib').nullcontext())
    monkeypatch.setattr(evaluation, 'archive_dead_worker_lock', lambda r: None)
    monkeypatch.setattr(evaluation, 'preflight', lambda **k: {})
    FixtureEnv.instances, FixturePolicy.instances = [], []
    monkeypatch.setattr(env, 'CubeEnv', FixtureEnv)
    monkeypatch.setattr(evaluation, 'model', lambda s, _: FixturePolicy(s))
    monkeypatch.setattr(evaluation, 'should_stop', lambda *a, **k: False)
    return tmp_path, cp


@pytest.mark.parametrize('horizon', [1, 4, None])
def test_evaluator_identity_clipping_and_executed_memory(evaluator, horizon):
    root, cp = evaluator
    run = root / '.runtime/evaluation/fixture'
    result = evaluation.evaluate(run, cp, [910000], execution_steps=horizon, max_seconds=20)
    assert result['complete']
    receipt = storage.read_json(run / 'episodes/000/episode.json')
    ident = storage.read_json(run / 'manifest.json')['identity']
    assert ('execution_action_steps' in ident) == (horizon is not None)
    assert receipt['clipped_actions'] == 5
    inputs = FixturePolicy.instances[0].inputs
    np.testing.assert_allclose([x[0, -3] for x in inputs], np.arange(5) * .08, atol=1e-7)
    with np.load(run / 'episodes/000/trace.npz') as blob:
        assert ('query_offset' in blob) == (horizon is not None)
        if horizon is not None:
            assert receipt['inference']['chunk_queries'] == (5 if horizon == 1 else 2)
    assert storage.read_json(cp / 'checkpoint.json') == {}


def test_mid_episode_pause_is_incomplete_then_replays_and_skips_commit(evaluator, monkeypatch):
    root, cp = evaluator
    run = root / '.runtime/evaluation/fixture'
    monkeypatch.setattr(evaluation, 'should_stop', lambda *a, **k: bool(FixtureEnv.instances and FixtureEnv.instances[-1].step_count >= 2))
    result = evaluation.evaluate(run, cp, [910000, 910001], execution_steps=1, max_seconds=20)
    assert result['completed'] == 0
    assert storage.read_json(run / 'progress.json')['status'] == 'PAUSED'
    with np.load(run / 'budget_partial_000.npz') as blob:
        assert len(blob['action']) == 2
    floor = telemetry.durable_elapsed(run)
    # A second pause updates an uncommitted replay snapshot and preserves its predecessor.
    FixtureEnv.instances = []
    evaluation.evaluate(run, cp, [910000, 910001], execution_steps=1, max_seconds=20, resume=True)
    assert len(list((run / 'partial_history').glob('*.npz'))) == 1
    monkeypatch.setattr(evaluation, 'should_stop', lambda *a, **k: False)
    result = evaluation.evaluate(run, cp, [910000, 910001], execution_steps=1, max_seconds=20, resume=True)
    assert result['completed'] == 2
    assert telemetry.durable_elapsed(run) >= floor
    original = (run / 'episodes/000/trace.npz').read_bytes()
    count = len(FixturePolicy.instances)
    evaluation.evaluate(run, cp, [910000, 910001], execution_steps=1, max_seconds=20, resume=True)
    assert len(FixturePolicy.instances) == count
    assert (run / 'episodes/000/trace.npz').read_bytes() == original
    with pytest.raises(ValueError, match='identity drift'):
        evaluation.evaluate(run, cp, [910000, 910001], execution_steps=4, max_seconds=20, resume=True)


def test_disk_drop_mid_episode_reports_pause_without_false_outcome(evaluator, monkeypatch):
    root, cp = evaluator
    run = root / '.runtime/evaluation/fixture'
    monkeypatch.setattr(evaluation.shutil, 'disk_usage', lambda p: SimpleNamespace(free=0 if FixtureEnv.instances and FixtureEnv.instances[-1].step_count >= 2 else 1000))
    result = evaluation.evaluate(run, cp, [910000], execution_steps=4, max_seconds=20, disk_floor_bytes=500)
    assert result['completed'] == 0
    p = storage.read_json(run / 'progress.json')
    assert p['status'] == 'PAUSED' and p['pause_reason'] == 'disk_free_below_frozen_floor'


def test_policy_workspace_violation_remains_eligible_failure_and_counts_query(evaluator, monkeypatch):
    root, cp = evaluator
    def reject(self, action):
        raise ValueError('Action leaves the development workspace')
    monkeypatch.setattr(FixtureEnv, 'step', reject)
    run = root / '.runtime/evaluation/workspace'
    r = evaluation.evaluate(run, cp, [910000], execution_steps=1, max_seconds=20)
    assert r['complete']
    receipt = storage.read_json(run / 'episodes/000/episode.json')
    assert receipt['termination'] == 'policy_failure' and receipt['success'] is False
    assert receipt['steps'] == 0 and receipt['inference']['chunk_queries'] == 1
