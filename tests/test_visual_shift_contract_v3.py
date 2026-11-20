"""Stage 02 regressions for the corrected PushT numerical contract, scoped statistics and controls.

CPU only.  No CUDA device is initialized, no policy weights are loaded and no real training or
evaluation job is executed; the trainer is exercised through an injectable stub policy, which is why
the contract module exposes `build_model`, `device` and `preserve_rng`.  Anything that would need a
real GPU is recorded as a skip, never as a pass.
"""
from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from research.generalization import execution_control as control  # noqa: E402
from research.generalization import scoped_stats  # noqa: E402
from research.generalization import student_contract_v3 as contract  # noqa: E402
from research.generalization import visual_shift_training as vstraining  # noqa: E402
from spatial.core import file_hash  # noqa: E402
from spatial.student_data import SampleStream  # noqa: E402
from spatial.student_train import train_spec  # noqa: E402

RUN = ROOT / 'runs/l1_visual_shift_bba838ac665e'
BUNDLE40 = ROOT / 'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json'
CONFIG_V1 = ROOT / 'configs/generalization/l1_visual_shift_v1.json'
EPS = 1e-8
RECIPE = train_spec()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


@pytest.fixture(scope='module')
def declared_ids():
    return sorted(read(CONFIG_V1)['data']['training_ids'])


@pytest.fixture(scope='module')
def bundle40():
    return read(BUNDLE40)


class FakeDataset:
    """Deterministic stand-in for CachedDataset.batch on CPU, with the same key set."""

    def __init__(self, rows, seed=7):
        self.rows = rows
        self.rng = np.random.default_rng(seed)

    def batch(self, indices, device):
        assert device == 'cpu', 'the contract must be device-parameterised for CPU testing'
        top, side, states, actions, pads = [], [], [], [], []
        for ep, t in indices:
            frames = self.rows[ep]['frames']
            idx = np.arange(t, t + 16)
            top.append(self.rng.random((3, 224, 224)).astype(np.float32))
            side.append(self.rng.random((3, 224, 224)).astype(np.float32))
            states.append(np.full(5, 1.5, dtype=np.float32))
            actions.append(np.stack([np.linspace(0.11, 0.30, 16),
                                     np.linspace(-0.05, 0.05, 16)], axis=1).astype(np.float32))
            pads.append(idx >= frames)
        return {'observation.images.cam_top': torch.from_numpy(np.stack(top)),
                'observation.images.cam_side': torch.from_numpy(np.stack(side)),
                'observation.state': torch.from_numpy(np.stack(states)),
                'action': torch.from_numpy(np.stack(actions)),
                'action_is_pad': torch.from_numpy(np.stack(pads))}


def synthetic_pre():
    """A pre-processor applying the same MEAN_STD math, with an application counter."""
    mean = {'observation.images.cam_top': np.array([.485, .456, .406]).reshape(3, 1, 1),
            'observation.images.cam_side': np.array([.485, .456, .406]).reshape(3, 1, 1),
            'observation.state': np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            'action': np.array([0.25, 0.0])}
    std = {'observation.images.cam_top': np.array([.229, .224, .225]).reshape(3, 1, 1),
           'observation.images.cam_side': np.array([.229, .224, .225]).reshape(3, 1, 1),
           'observation.state': np.array([1.0, 2.0, 2.0, 1.0, 1.0]),
           'action': np.array([0.05, 0.05])}
    counter = {'calls': 0}

    def pre(batch):
        counter['calls'] += 1
        out = dict(batch)
        for key in mean:
            out[key] = (batch[key] - torch.tensor(mean[key], dtype=torch.float32)) / (
                torch.tensor(std[key], dtype=torch.float32) + EPS)
        return out
    return pre, counter


class StubPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(2, 2)
        self.seen = []

    def forward(self, batch):
        self.seen.append({key: value.clone() for key, value in batch.items()})
        target = batch['action']
        loss = (self.proj(target) - target).abs().mean()
        return loss, {}

    def predict_action_chunk(self, batch):
        self.seen.append({key: value.clone() for key, value in batch.items()})
        return self.proj(batch['action'])


def make_optimizer_scheduler(policy):
    optimizer = torch.optim.SGD(policy.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: contract.learning_rate_multiplier(step, RECIPE))
    return optimizer, scheduler


def dataset_rows(count=2, frames=64):
    return [{'frames': frames, 'id': f'fake{i}', 'cell': 'home'} for i in range(count)]


@pytest.fixture
def project_tmp():
    """`CachedDataset` resolves through `inside(ROOT, ...)`, so it can only read in-project paths."""
    import shutil
    import uuid
    folder = ROOT / '.runtime/tmp' / ('l1vs_contract_' + uuid.uuid4().hex[:8])
    folder.mkdir(parents=True, exist_ok=True)
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# --- R1: the corrected numerical path -------------------------------------------------------------
def test_preprocess_applies_the_preprocessor_exactly_once():
    pre, counter = synthetic_pre()
    batch = contract.preprocess_once(FakeDataset(dataset_rows()), [(0, 0), (0, 1)], 'cpu', pre, None)
    assert counter['calls'] == 1
    assert batch['observation.images.cam_top'].dtype == torch.float32


def test_contract_batch_differs_from_the_legacy_feed_and_the_legacy_feed_lacks_normalization():
    """The load-bearing regression.

    The legacy update() body fed `dataset.batch(...)` straight into forward, so this asserts that
    feed is un-normalized while the corrected feed is normalized.  If someone "fixes" the test by
    pre-processing the legacy copy, the legacy assertions fail — the test discriminates behaviour,
    not function names.
    """
    pre, counter = synthetic_pre()
    data = FakeDataset(dataset_rows())
    indices = [(0, 0), (0, 1)]
    corrected = contract.preprocess_once(data, indices, 'cpu', pre, None)
    legacy = data.batch(indices, 'cpu')

    assert counter['calls'] == 1                       # legacy path never reached the pre-processor
    assert 0.0 <= float(legacy['observation.images.cam_top'].min())
    assert float(legacy['observation.images.cam_top'].max()) <= 1.0
    # raw x stays in the physical metre band; normalization centres it, so the sign of the mean is
    # the discriminator rather than an incidental range overlap
    assert float(legacy['action'][:, :, 0].mean()) == pytest.approx(0.205, abs=1e-3)
    assert float(corrected['action'][:, :, 0].mean()) < -0.5
    assert not torch.allclose(legacy['action'], corrected['action'], atol=1e-3)
    assert float(corrected['action'].min()) < -1.0
    assert float(corrected['observation.images.cam_top'].min()) < 0.0


def test_double_preprocessing_is_detectable_because_mean_std_is_not_idempotent():
    pre, _counter = synthetic_pre()
    data = FakeDataset(dataset_rows())
    once = contract.preprocess_once(data, [(0, 0)], 'cpu', pre, None)
    twice = pre(once)
    assert not torch.allclose(once['action'], twice['action'], atol=1e-6)


def test_pad_mask_survives_the_contract_unchanged():
    pre, _counter = synthetic_pre()
    data = FakeDataset(dataset_rows(1, frames=20))
    indices = [(0, 5), (0, 10)]
    raw = data.batch(indices, 'cpu')
    processed = contract.preprocess_once(data, indices, 'cpu', pre, None)
    assert torch.equal(raw['action_is_pad'], processed['action_is_pad'])
    assert processed['action_is_pad'].dtype == torch.bool
    assert bool(processed['action_is_pad'].any())


def test_update_runs_one_pre_pass_per_microbatch_and_backprops_on_normalized_targets():
    pre, counter = synthetic_pre()
    data = FakeDataset(dataset_rows(2))
    policy = StubPolicy()
    optimizer, scheduler = make_optimizer_scheduler(policy)
    stream = SampleStream([row['frames'] for row in data.rows], RECIPE['seed'] + 10000)
    row = contract.update(policy, pre, optimizer, scheduler, data, stream, RECIPE, None, 'cpu')
    assert row['preprocessor_applications'] == RECIPE['accumulate']
    assert counter['calls'] == RECIPE['accumulate']
    assert len(policy.seen) == RECIPE['accumulate']
    for seen in policy.seen:
        assert float(seen['action'].min()) < 0.0
        assert float(seen['observation.images.cam_top'].min()) < 0.0
    assert math.isfinite(row['loss'])
    assert any(parameter.grad is not None for parameter in policy.parameters())


def test_augmentation_is_applied_before_normalization_and_touches_only_the_cameras():
    pre, counter = synthetic_pre()
    data = FakeDataset(dataset_rows(2))
    augmentation = vstraining.build_augmentation('digest-for-test', 'T', 4401)
    indices = [(0, 0), (0, 1), (1, 0), (1, 1)]
    processed = contract.preprocess_once(data, indices, 'cpu', pre, augmentation)
    unaugmented = contract.preprocess_once(data, indices, 'cpu', pre, None)
    assert counter['calls'] == 2
    for key in ('action', 'observation.state', 'action_is_pad'):
        assert torch.equal(processed[key], unaugmented[key])
    assert not torch.equal(processed['observation.images.cam_top'],
                           unaugmented['observation.images.cam_top'])


def test_control_and_treatment_arms_share_one_numerical_path():
    pre, _counter = synthetic_pre()
    data = FakeDataset(dataset_rows(2))
    augmentation = vstraining.build_augmentation('digest-for-test', 'T', 4401)
    indices = [(0, 0), (0, 1), (1, 0), (1, 1)]
    control_batch = contract.preprocess_once(data, indices, 'cpu', pre, None)
    treated_batch = contract.preprocess_once(data, indices, 'cpu', pre, augmentation)
    assert set(control_batch) == set(treated_batch)
    for key in contract.CAMERA_KEYS:
        assert control_batch[key].shape == treated_batch[key].shape
        assert control_batch[key].dtype == treated_batch[key].dtype
    assert float(control_batch['observation.images.cam_top'].min()) < 0.0
    assert float(treated_batch['observation.images.cam_top'].min()) < 0.0


def test_a_preprocessor_that_returns_a_non_mapping_or_drops_keys_is_refused():
    data = FakeDataset(dataset_rows(1))
    with pytest.raises(TypeError):
        contract.preprocess_once(data, [(0, 0)], 'cpu', lambda batch: ['not', 'a', 'mapping'], None)

    def dropping(batch):
        out = dict(batch)
        out.pop('action')
        return out
    with pytest.raises(ValueError, match='dropped the required key'):
        contract.preprocess_once(data, [(0, 0)], 'cpu', dropping, None)


def test_schedule_denominator_stays_5000_through_a_100_update_prefix():
    c = dict(RECIPE)
    assert c['updates'] == 5000 and c['warmup'] == 500
    assert contract.learning_rate_multiplier(100, c) == pytest.approx(100 / 500)
    assert contract.learning_rate_multiplier(500, c) == pytest.approx(1.0)
    assert contract.learning_rate_multiplier(2750, c) == pytest.approx(0.5, abs=1e-9)
    assert contract.learning_rate_multiplier(5000, c) == pytest.approx(0.0)
    assert all(contract.learning_rate_multiplier(step, c) >= 0.0 for step in range(0, 5001))
    # a 100-update prefix must not rescale anything: the same step gives the same multiplier
    prefix_reading = dict(c, updates=5000)
    assert (contract.learning_rate_multiplier(100, prefix_reading)
            == contract.learning_rate_multiplier(100, c))


def test_validation_l1_compares_prediction_and_target_in_one_space():
    pre, _counter = synthetic_pre()
    data = FakeDataset(dataset_rows(2, frames=40))
    policy = StubPolicy()
    value = contract.validation_l1(policy, pre, data, 'cpu', preserve_rng=False)
    assert np.isfinite(value)
    assert len(policy.seen) == 2
    assert float(policy.seen[0]['action'].min()) < 0.0
    assert policy.training                       # eval mode is restored afterwards


def test_full_state_resume_restores_the_augmentation_stream_and_rng():
    augmentation = vstraining.build_augmentation('digest-resume', 'T', 4401)
    saved = copy.deepcopy(augmentation.state())
    first = augmentation.rng.draw_batch(4)
    augmentation.restore(saved)
    assert augmentation.rng.draw_batch(4) == first
    # capture before drawing, so the replay reproduces the same draw rather than the next one
    stream = SampleStream([64, 64], 12345)
    saved_stream = copy.deepcopy(stream.state())
    drawn = stream.draw(4)
    other = SampleStream([64, 64], 999)
    other.restore(saved_stream)
    assert other.draw(4) == drawn


# --- identity isolation: why nothing lives under src/ ---------------------------------------------
def test_the_repair_added_no_file_under_src_and_moved_no_src_bytes():
    """`code_fingerprint()` hashes every .py under src/, so frozen identities depend on this."""
    from spatial.runtime import code_fingerprint
    recorded = read(RUN / 'train_c_seed4401/manifest.json')['code']
    current = code_fingerprint()
    assert set(current) == set(recorded), 'a source file was added or removed under src/'
    for name in ('src\\spatial\\student_train.py', 'src\\spatial\\student_data.py',
                 'src\\spatial\\backend.py'):
        assert current[name] == recorded[name], f'{name} bytes moved during the repair'
    identity = contract.contract_identity()
    assert identity['reused_spatial_sha256']['student_train.py'] == recorded[
        'src\\spatial\\student_train.py']
    assert identity['contract_source_sha256'] == file_hash(
        ROOT / 'research/generalization/student_contract_v3.py')
    assert identity['contract_version'] == 'student-contract-v3'


# --- R2: scoped statistics ------------------------------------------------------------------------
def test_scoped_bundle_fits_the_exact_declared_24_and_excludes_the_other_16(tmp_path, declared_ids,
                                                                           bundle40):
    path, bundle = scoped_stats.build_scoped_bundle(BUNDLE40, declared_ids,
                                                   tmp_path / 'bundle24.json')
    assert bundle['fitting_ids'] == declared_ids == bundle['train_ids']
    assert len(bundle['fitting_ids']) == 24
    assert len(bundle['source']['excluded_train_ids']) == 16
    assert bundle['validation_ids'] == sorted(bundle40['validation_ids'])
    report = scoped_stats.verify_scoped_bundle(path)
    assert report['verdict'] == 'PASS'
    assert report['excluded_from_scope'] == 16
    for feature in ('observation.state', 'action'):
        assert bundle['observations_per_feature'][feature] > 0


def test_scoped_24_statistics_differ_from_the_historical_40_scope(tmp_path, declared_ids, bundle40):
    """Numeric proof that the historical bundle was not a 24-ID estimate."""
    _path, bundle = scoped_stats.build_scoped_bundle(BUNDLE40, declared_ids,
                                                    tmp_path / 'bundle24.json')
    for feature in ('observation.state', 'action'):
        assert bundle['stats'][feature]['mean'] != bundle40['stats'][feature]['mean'], feature


def test_scoped_bundle_refuses_heldout_and_unknown_ids(tmp_path, declared_ids, bundle40):
    held_out = bundle40['validation_ids'][0]
    with pytest.raises(ValueError, match='non-train ID'):
        scoped_stats.build_scoped_bundle(BUNDLE40, declared_ids + [held_out],
                                        tmp_path / 'bad.json')
    with pytest.raises(ValueError, match='absent from the source catalog'):
        scoped_stats.build_scoped_bundle(BUNDLE40, declared_ids + ['0' * 64], tmp_path / 'bad2.json')


def test_scoped_bundle_refuses_overwrite_and_rejects_membership_drift(tmp_path, declared_ids):
    path, _bundle = scoped_stats.build_scoped_bundle(BUNDLE40, declared_ids,
                                                    tmp_path / 'bundle24.json')
    with pytest.raises(ValueError, match='refusing silent overwrite'):
        scoped_stats.build_scoped_bundle(BUNDLE40, sorted(declared_ids[:-1]), path, overwrite=True)
    again_path, _again = scoped_stats.build_scoped_bundle(BUNDLE40, declared_ids, path)
    assert again_path == path
    tampered = json.loads(path.read_text(encoding='utf-8'))
    tampered['stats']['action']['mean'][0] += 1e-6
    path.write_text(json.dumps(tampered), encoding='utf-8')
    with pytest.raises(ValueError, match='do not reproduce'):
        scoped_stats.verify_scoped_bundle(path)


def test_image_constants_stay_declared_constants(tmp_path, declared_ids):
    _path, bundle = scoped_stats.build_scoped_bundle(BUNDLE40, declared_ids,
                                                    tmp_path / 'bundle24.json')
    for key in scoped_stats.IMAGE_KEYS:
        assert bundle['stats_estimation'][key] == 'fixed declared constants, not fitted'
        assert 'estimation' not in bundle['stats'][key]
        assert bundle['stats'][key]['mean'] == scoped_stats.FIXED_IMAGE_STATS['mean']


def test_scoped_statistics_hold_only_numbers_because_the_learner_tensorizes_every_entry(
        tmp_path, declared_ids):
    """`spatial.student_train.make_student` turns every named value of every feature into a float
    tensor, so provenance text parked beside mean/std kills the job at its first GPU execution.
    The 554a84961a4d prefix died exactly this way on `observation.images.cam_top.estimation`."""
    _path, bundle = scoped_stats.build_scoped_bundle(BUNDLE40, declared_ids,
                                                    tmp_path / 'bundle24.json')
    for feature, values in bundle['stats'].items():
        assert set(values) <= {'mean', 'std', 'min', 'max'}, feature
    scoped_stats.require_numeric_statistics(bundle['stats'])
    damaged = {'observation.images.cam_top': {'mean': [[[0.5]]],
                                              'estimation': 'fixed declared constants'}}
    with pytest.raises(ValueError, match='non-numeric statistic'):
        scoped_stats.require_numeric_statistics(damaged)
    nested = {'observation.images.cam_top': {'mean': [[['text']]]}}
    with pytest.raises(ValueError, match='non-numeric statistic'):
        scoped_stats.require_numeric_statistics(nested)


def test_untouched_loader_accepts_the_scoped_bundle(project_tmp, declared_ids):
    from spatial.student_data import CachedDataset
    path, _bundle = scoped_stats.build_scoped_bundle(BUNDLE40, declared_ids,
                                                    project_tmp / 'bundle24.json')
    dataset = CachedDataset(str(path), declared_ids[:2])
    batch = dataset.batch([(0, 0), (1, 0)], 'cpu')
    assert batch['action'].shape == (2, 16, 2)
    assert 0.0 <= float(batch['observation.images.cam_top'].min())
    assert float(batch['observation.images.cam_top'].max()) <= 1.0


# --- R3: authorization, ledger, gate, GPU ownership ----------------------------------------------
AUTH_TEMPLATE = {'schema': 'test', 'execution_enabled': True, 'authorized_by_user': True,
                 'authorized_actions': ['timing_prefix', 'full_pilot'],
                 'protocol_digest12': 'a' * 12, 'cap_hours': 24}


def write_auth(tmp_path, **overrides):
    record = dict(AUTH_TEMPLATE)
    record.update(overrides)
    path = tmp_path / 'AUTH.json'
    path.write_text(json.dumps(record, indent=2), encoding='utf-8')
    return path


def test_authorization_accepts_a_matching_instruction(tmp_path):
    result = control.require_authorized(write_auth(tmp_path), 'eval_cell', 'a' * 64, 24)
    assert result['action'] == 'eval_cell' and result['cap_hours'] == 24.0


def test_authorization_refuses_an_ungranted_action(tmp_path):
    marker = write_auth(tmp_path, authorized_actions=['timing_prefix'])
    with pytest.raises(control.AuthorizationError, match='not covered'):
        control.require_authorized(marker, 'eval_cell', 'a' * 64, 24)


def test_authorization_refuses_a_protocol_digest_mismatch(tmp_path):
    with pytest.raises(control.AuthorizationError, match='protocol_digest12'):
        control.require_authorized(write_auth(tmp_path), 'train_job', 'b' * 64, 24)


def test_authorization_refuses_a_cap_and_revision_mismatch(tmp_path):
    with pytest.raises(control.AuthorizationError, match='cap_hours'):
        control.require_authorized(write_auth(tmp_path), 'train_job', 'a' * 64, 30)
    marker = write_auth(tmp_path, run='runs/other')
    with pytest.raises(control.AuthorizationError, match='record run'):
        control.require_authorized(marker, 'train_job', 'a' * 64, 24, run_root='runs/this')


def test_authorization_refuses_a_missing_marker_boolean_only_records_and_unknown_actions(tmp_path):
    with pytest.raises(control.AuthorizationError, match='absent'):
        control.require_authorized(tmp_path / 'nothing.json', 'train_job', 'a' * 64, 24)
    with pytest.raises(control.AuthorizationError):
        control.require_authorized(write_auth(tmp_path, authorized_by_user=False,
                                             execution_enabled=False), 'train_job', 'a' * 64, 24)
    weak = tmp_path / 'weak.json'
    weak.write_text(json.dumps({'execution_enabled': True, 'authorized_by_user': True,
                                'protocol_digest12': 'a' * 64, 'cap_hours': 24}), encoding='utf-8')
    with pytest.raises(control.AuthorizationError, match='authorized_actions'):
        control.require_authorized(weak, 'train_job', 'a' * 64, 24)
    with pytest.raises(control.AuthorizationError, match='unknown action'):
        control.require_authorized(write_auth(tmp_path), 'replay_the_best_seed', 'a' * 64, 24)


def build_fake_run(root):
    (root / 'train_c_seed1').mkdir(parents=True)
    (root / 'train_c_seed1' / 'elapsed.json').write_text('{"seconds": 3600}', encoding='utf-8')
    (root / 'train_c_seed1' / 'prefix_state.json').write_text('{"step": 100}', encoding='utf-8')
    (root / 'train_c_seed1' / 'failure_deadbeef.json').write_text('{"status": "PAUSED"}',
                                                                 encoding='utf-8')
    (root / 'eval_c_seed1_home').mkdir(parents=True)
    (root / 'eval_c_seed1_home' / 'elapsed.json').write_text('{"seconds": 1800}', encoding='utf-8')


def test_ledger_counts_each_logical_job_once_and_the_prefix_is_not_added_twice(tmp_path):
    build_fake_run(tmp_path)
    ledger = control.campaign_hours(tmp_path)
    assert ledger['entities_counted'] == 2
    assert ledger['training_seconds'] == 3600.0
    assert ledger['evaluation_seconds'] == 1800.0
    assert ledger['total_seconds'] == 5400.0
    assert ledger['prefix_jobs_counted_inside_their_own_training_job'] == ['train_c_seed1']
    assert ledger['technical_retry_attempt_records'] == ['train_c_seed1/failure_deadbeef.json']
    assert control.assert_within_cap(ledger, 24)['used_hours'] == pytest.approx(1.5)


def test_ledger_blocks_an_exhausted_resume(tmp_path):
    build_fake_run(tmp_path)
    with pytest.raises(RuntimeError, match='refused'):
        control.assert_within_cap(control.campaign_hours(tmp_path), 1.0, stage='resume')


CELL = {'id': 'c' * 20, 'count': 3, 'checkpoint': 'runs/x/eval_c_seed1_home'}


def seeded_gate(cell, jobs_hash, valid=100, verdict='PASS', observed=None, elapsed=True):
    directory = Path(cell['run'])
    (directory / 'episodes').mkdir(parents=True, exist_ok=True)
    for index in range(int(cell['count'] if observed is None else observed)):
        (directory / 'episodes' / f'{index:03d}.json').write_text('{}', encoding='utf-8')
    gate = {'verdict': verdict, 'cell': cell['id'], 'checkpoint': cell['checkpoint'],
            'jobs_hash': jobs_hash, 'expected': cell['count'],
            'observed': cell['count'] if observed is None else observed,
            'errors': [], 'unexpected': [], 'valid': valid}
    (directory / 'gate.json').write_text(json.dumps(gate), encoding='utf-8')
    if elapsed:
        (directory / 'elapsed.json').write_text('{"seconds": 10}', encoding='utf-8')
    return directory


def test_gate_completion_requires_far_more_than_a_filename(tmp_path):
    cell = dict(CELL, run=str(tmp_path / 'good'))
    skip, reasons = control.gate_is_complete(seeded_gate(cell, 'hash1'), cell, 'hash1', 80)
    assert skip and reasons == []

    bare = tmp_path / 'bare'
    bare.mkdir()
    (bare / 'gate.json').write_text('{"verdict": "PASS"}', encoding='utf-8')
    skip, reasons = control.gate_is_complete(bare, cell, 'hash1', 80)
    assert not skip and any('identity' in reason for reason in reasons)

    corrupt = tmp_path / 'corrupt'
    corrupt.mkdir()
    (corrupt / 'gate.json').write_text('{not json', encoding='utf-8')
    skip, reasons = control.gate_is_complete(corrupt, cell, 'hash1', 80)
    assert not skip and 'unreadable' in reasons[0]

    for name, kwargs in (('failed', {'verdict': 'FAILED'}),
                         ('drift', {'jobs_hash_override': 'other'}),
                         ('thin', {'valid': 79}),
                         ('uncounted', {'elapsed': False}),
                         ('partial', {'observed': 2})):
        target = dict(CELL, run=str(tmp_path / name))
        directory = seeded_gate(target, kwargs.pop('jobs_hash_override', 'hash1'), **kwargs)
        skip, reasons = control.gate_is_complete(directory, cell, 'hash1', 80)
        assert not skip, f'{name} was skipped anyway'


def test_gpu_ownership_fails_closed_and_never_blocks_on_process_names(monkeypatch):
    class Result:
        def __init__(self, stdout, returncode=0, stderr=''):
            self.stdout, self.returncode, self.stderr = stdout, returncode, stderr

    def stub_run(rows, returncode=0, stderr=''):
        def run(command, **kwargs):
            assert '--query-compute-apps' in ' '.join(command)
            return Result(rows, returncode, stderr)
        return run

    import os
    monkeypatch.setattr(subprocess, 'run', stub_run(''))
    idle = control.gpu_ownership()
    assert idle['state'] == 'IDLE' and not idle['busy'] and idle['pids'] == []

    monkeypatch.setattr(subprocess, 'run', stub_run(f'{os.getpid()}, python.exe\n'))
    assert control.gpu_ownership()['state'] == 'IDLE'

    monkeypatch.setattr(subprocess, 'run', stub_run('8888, mujoco_viewer.exe\n'))
    busy = control.gpu_ownership()
    assert busy['state'] == 'BUSY' and busy['busy']
    assert busy['foreign_pids'] == [{'pid': 8888, 'process_name': 'mujoco_viewer.exe'}]

    monkeypatch.setattr(subprocess, 'run', stub_run('No running processes found\n'))
    ambiguous = control.gpu_ownership()
    assert ambiguous['state'] == 'AMBIGUOUS' and ambiguous['busy']

    monkeypatch.setattr(subprocess, 'run', stub_run('', returncode=1, stderr='driver gone'))
    assert control.gpu_ownership()['state'] == 'UNKNOWN'

    def boom(command, **kwargs):
        raise OSError('nvidia-smi not installed')
    monkeypatch.setattr(subprocess, 'run', boom)
    assert control.gpu_ownership()['busy']


# --- R4: the V2 config-schema gap, checked without fabricating authorization --------------------
def test_v2_validation_cells_is_an_explicit_null_not_a_missing_key():
    """Stage 02 correction to audit blocker B1/B2.

    Stage 01 reported that `scripts/l1_visual_shift_v2_train.py:79` would raise KeyError because
    `training.validation_cells` was "absent".  It is **present with the value null**, and the config
    carries `validation_note` stating that null means the five registered validation episodes.  The
    bracket access therefore returns None and never raises.  The instrument that failed was
    `dict.get()`, which conflates a missing key with an explicit null.
    """
    v2_config = read(ROOT / 'configs/generalization/l1_visual_shift_v2.json')
    training = v2_config['training']
    assert 'validation_cells' in training
    assert training['validation_cells'] is None
    assert 'null means the five registered validation episodes' in training['validation_note']
    assert training['validation_cells'] is None          # the real bracket access, no exception
    source = (ROOT / 'scripts/l1_visual_shift_v2_train.py').read_text(encoding='utf-8-sig')
    assert "cfg['training']['validation_cells']" in source


def test_v3_config_must_state_the_validation_scope_without_relying_on_a_null():
    path = ROOT / 'configs/generalization/l1_visual_shift_v3.json'
    if not path.is_file():
        pytest.skip('the v3 protocol config has not been written yet')
    cfg = read(path)
    assert cfg['training']['validation_cells'] == ['home'], cfg['training']['validation_cells']
    selection = cfg['training']['checkpoint_selection']
    assert selection['rule'] == 'final_step_005000'
    # the property that matters is which rule is selected, not whether a word appears somewhere;
    # v3 records validation_best explicitly as forbidden, so assert its status rather than its absence
    assert selection['validation_best'] == 'forbidden'
    assert any('v2 rule' in item for item in selection['forbidden'])
