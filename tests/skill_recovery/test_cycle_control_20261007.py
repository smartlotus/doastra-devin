"""Tests for the 2026-10-07 pause protection / lossless resume control path.

These are load-bearing on purpose: the bug they regression-test is that a
paused FTE stage could never be resumed, because
``execution.check_authorization`` refuses dispatch while ``STOP`` exists and
nothing in the cycle consumed that marker. Test 1 reproduces exactly that
sequence (dispatch refused -> resume -> dispatch allowed) instead of only
checking that files move around.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pytest

from research.skill_recovery import cycle_control as cc
from research.deployment_efficiency import execution


def make_run(tmp_path, name='run'):
    run = tmp_path / name
    run.mkdir(parents=True)
    return run


def auth_document(digest='abc123', action='fte-train', cap_hours=1.0):
    return {'schema': 'deployment-efficiency-authorization-v1',
            'execution_enabled': True,
            'authorized_by_user': 'user-authorized-fte-20261007',
            'authorized_actions': [action],
            'protocol_digest': digest,
            'cap_hours': cap_hours}


# ---------------------------------------------------------------- the bug

def test_dispatch_is_refused_while_stopped_and_allowed_after_resume(tmp_path):
    """The regression: pause -> resume must actually re-open dispatch."""
    run = make_run(tmp_path)
    auth = auth_document()
    (run / 'STOP').write_text('pause requested\n', encoding='utf-8')
    with pytest.raises(PermissionError, match='STOP present'):
        execution.check_authorization(auth, action='fte-train',
                                      protocol_digest='abc123', run_root=run)

    cc.resume(run, note='user said continue', stage='train_pilot')

    # Same call now succeeds: the cap is returned, nothing was reset.
    assert execution.check_authorization(auth, action='fte-train',
                                         protocol_digest='abc123',
                                         run_root=run) == 3600.0


def test_resume_archives_the_marker_instead_of_deleting_evidence(tmp_path):
    run = make_run(tmp_path)
    (run / 'STOP').write_text('pause requested by operator\n', encoding='utf-8')
    (run / 'PAUSE_REQUEST.json').write_text(json.dumps({'last_unit': 'x'}),
                                            encoding='utf-8')

    result = cc.resume(run, note='operator resume', stage='train_full')

    assert not (run / 'STOP').exists()
    assert not (run / 'PAUSE_REQUEST.json').exists()
    archived = list((run / 'pause_history').iterdir())
    assert len(archived) == 2
    assert any('STOP' in path.name for path in archived)
    assert 'pause requested by operator' in \
        next(path for path in archived if path.name.endswith('STOP')).read_text(
            encoding='utf-8')
    assert {item.rsplit('-', 1)[-1] for item in result['archived_markers']} == \
        {'STOP', 'PAUSE_REQUEST.json'}


def test_resume_refuses_unknown_run_and_fresh_run(tmp_path):
    missing = tmp_path / 'never_created'
    with pytest.raises(SystemExit, match='does not exist'):
        cc.resume(missing, note='oops', stage='cache_features')

    fresh = make_run(tmp_path, 'fresh')
    with pytest.raises(SystemExit, match='nothing to'):
        cc.resume(fresh, note='oops', stage='cache_features')


def test_resume_refused_while_a_live_worker_owns_the_run(tmp_path):
    run = make_run(tmp_path)
    (run / 'STOP').write_text('', encoding='utf-8')
    (run / 'PAUSE_REQUEST.json').write_text(json.dumps({'last_unit': 'u'}),
                                            encoding='utf-8')
    heartbeat = run / 'heartbeat.json'
    heartbeat.write_text(json.dumps({'status': 'RUNNING', 'last_unit': 'u'}),
                         encoding='utf-8')

    with pytest.raises(SystemExit, match='still RUNNING'):
        cc.resume(run, note='too early', stage='replay')

    # The marker survives the refusal - a rejected resume must not half-pause.
    assert (run / 'STOP').exists()

    # Same directory becomes resumable once the heartbeat goes stale (crash).
    past = time.time() - 4000
    os.utime(heartbeat, (past, past))
    assert cc.resume(run, note='owner died', stage='replay')['ok'] is True


# ------------------------------------------------------------ pause states

def test_requested_and_paused_are_different_states(tmp_path):
    run = make_run(tmp_path)
    assert cc.pause_state(run)['status'] == 'NOT_STARTED'

    cc.request_pause(run, note='please pause', stage='train_pilot')
    state = cc.pause_state(run)
    assert state['status'] == 'PAUSE_REQUESTED'
    assert state['stop_present'] is True
    assert state['pause_request'] is None

    (run / 'PAUSE_REQUEST.json').write_text(json.dumps({'last_unit': 'w'}),
                                            encoding='utf-8')
    state = cc.pause_state(run)
    assert state['status'] == 'PAUSED'
    assert state['pause_request']['last_unit'] == 'w'


def test_budget_exhaustion_is_its_own_state(tmp_path):
    run = make_run(tmp_path)
    (run / 'BUDGET_EXHAUSTED.json').write_text(json.dumps({'stage': 'train'}),
                                               encoding='utf-8')
    assert cc.pause_state(run)['status'] == 'BUDGET_EXHAUSTED'


def test_live_owner_is_reported_from_a_fresh_running_heartbeat(tmp_path):
    run = make_run(tmp_path)
    (run / 'heartbeat.json').write_text(json.dumps({'status': 'RUNNING'}),
                                        encoding='utf-8')
    state = cc.pause_state(run)
    assert state['live_owner'] is True and state['status'] == 'RUNNING'

    (run / 'heartbeat.json').write_text(json.dumps({'status': 'COMPLETE'}),
                                        encoding='utf-8')
    assert cc.pause_state(run)['live_owner'] is False


def test_pause_request_touches_only_its_own_run(tmp_path):
    """Scoping: pausing one stage must not stamp its siblings."""
    first, second = make_run(tmp_path, 'a'), make_run(tmp_path, 'b')
    cc.request_pause(first, note='stop the pilot', stage='train_pilot')
    assert (first / 'STOP').exists()
    assert not (second / 'STOP').exists()
    assert cc.pause_state(second)['status'] == 'NOT_STARTED'


def test_pause_on_missing_run_is_reported_not_written(tmp_path):
    result = cc.request_pause(tmp_path / 'ghost', note='x', stage='dev_eval')
    assert result['ok'] is False
    assert 'does not exist' in result['reason']
    assert not (tmp_path / 'ghost').exists()


def test_double_pause_does_not_rewrite_the_marker(tmp_path):
    run = make_run(tmp_path)
    first = cc.request_pause(run, note='one', stage='replay')
    second = cc.request_pause(run, note='two', stage='replay')
    assert first['created_marker'] is True and second['created_marker'] is False
    document = json.loads((run / 'PAUSE_EVENTS.json').read_text(encoding='utf-8'))
    assert [event['event'] for event in document['events']] ==         ['pause_requested', 'pause_requested']


# --------------------------------------------------------- budget integrity

def test_resume_preserves_the_cumulative_budget_ledger(tmp_path):
    """A resume must not silently buy more time (execution.Budget schema)."""
    run = make_run(tmp_path)
    ledger = {'spent_seconds': 912.5,
              'entries': [{'label': 'unit-1', 'seconds': 912.5}]}
    (run / 'budget_ledger.json').write_text(json.dumps(ledger), encoding='utf-8')
    (run / 'authorization.json').write_text(json.dumps(
        auth_document(cap_hours=1.0)), encoding='utf-8')
    (run / 'PAUSE_REQUEST.json').write_text(json.dumps({'last_unit': 'unit-1'}),
                                            encoding='utf-8')

    result = cc.resume(run, note='continue same budget', stage='train_full')

    assert json.loads((run / 'budget_ledger.json').read_text(encoding='utf-8')) == ledger
    assert result['budget_used_s_at_resume'] == 912.5
    assert result['budget_cap_s'] == 3600.0
    state = cc.pause_state(run)
    assert state['budget_used_s'] == 912.5 and state['budget_cap_s'] == 3600.0


# ------------------------------------------------------------------ chain

def test_chain_resume_clears_the_stage_it_is_sitting_on(tmp_path, monkeypatch):
    chain_run = make_run(tmp_path, 'chain')
    stage_run = make_run(tmp_path, 'bridge')
    monkeypatch.setitem(cc.STAGE_RUNS, 'train_pilot', str(stage_run))
    (chain_run / 'CHAIN_STATE.json').write_text(json.dumps({
        'stages': [{'name': 'train_pilot', 'status': 'PAUSED'},
                   {'name': 'gate:train_pilot', 'status': 'PASS'}]}),
        encoding='utf-8')
    (chain_run / 'STOP').write_text('', encoding='utf-8')
    (stage_run / 'STOP').write_text('', encoding='utf-8')
    (stage_run / 'PAUSE_REQUEST.json').write_text(json.dumps({'stage': 'train'}),
                                                 encoding='utf-8')

    result = cc.resume_chain(chain_run, note='operator resumed the chain')

    assert not (chain_run / 'STOP').exists()
    assert not (stage_run / 'STOP').exists()
    assert not (stage_run / 'PAUSE_REQUEST.json').exists()
    assert [entry['stage'] for entry in result['resumed']] == ['chain',
                                                              'train_pilot']
    # gate records are not stages and must never be treated as one
    assert len(result['resumed']) == 2


def test_chain_resume_leaves_an_unpaused_sibling_alone(tmp_path, monkeypatch):
    chain_run = make_run(tmp_path, 'chain')
    stage_run = make_run(tmp_path, 'bridge')
    other_run = make_run(tmp_path, 'dev')
    monkeypatch.setitem(cc.STAGE_RUNS, 'train_pilot', str(stage_run))
    monkeypatch.setitem(cc.STAGE_RUNS, 'dev_eval', str(other_run))
    (chain_run / 'CHAIN_STATE.json').write_text(json.dumps({
        'stages': [{'name': 'train_pilot', 'status': 'COMPLETE'}]}), encoding='utf-8')
    (chain_run / 'PAUSE_REQUEST.json').write_text('{}', encoding='utf-8')
    (other_run / 'STOP').write_text('', encoding='utf-8')

    result = cc.resume_chain(chain_run, note='resume chain only')

    assert len(result['resumed']) == 1
    assert (other_run / 'STOP').exists()


# -------------------------------------------------------------------- CLI

def test_cli_status_lists_every_registered_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, 'ROOT', tmp_path)
    payload = json.loads(cc.main(['status']))
    assert set(payload) == set(cc.STAGE_RUNS)
    assert all(value == 'NO_RUN' for value in payload.values())


def test_cli_pause_then_resume_roundtrip(tmp_path):
    run = make_run(tmp_path)
    cc.main(['pause', '--run', str(run), '--note', 'via cli'])
    assert json.loads(cc.main(['status', '--run', str(run)]))['status'] == \
        'PAUSE_REQUESTED'
    result = json.loads(cc.main(['resume', '--run', str(run), '--note', 'via cli']))
    assert result['ok'] is True
    assert json.loads(cc.main(['status', '--run', str(run)]) )['status'] == \
        'NOT_STARTED'


def test_cli_all_fte_pauses_each_distinct_run_directory_once(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, 'ROOT', tmp_path)
    first = tmp_path / 'runs' / 'a'
    second = tmp_path / 'runs' / 'b'
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    monkeypatch.setattr(cc, 'STAGE_RUNS', {'train_pilot': 'runs/a',
                                           'train_full': 'runs/a',
                                           'dev_eval': 'runs/b'})

    results = json.loads(cc.main(['pause', '--all-fte', '--note', 'stop cycle']))

    assert set(results) == {'runs/a', 'runs/b'}
    assert all(item['ok'] for item in results.values())
    assert (first / 'STOP').exists() and (second / 'STOP').exists()


def test_registered_stage_runs_match_the_chain_defaults():
    """The BAT surface and fte_chain must keep pointing at the same directories.

    If a stage's run dir drifts from the chain default, a scoped pause would
    write STOP where no worker is looking.
    """
    from research.skill_recovery import fte_chain

    assert cc.STAGE_RUNS['chain'] ==         fte_chain.DEFAULT_CHAIN_RUN.relative_to(fte_chain.ROOT).as_posix()
    assert cc.STAGE_RUNS['deployment_fit'] == str(fte_chain.DEFAULT_FIT_RUN)
    assert cc.STAGE_RUNS['cache_features'] == str(fte_chain.DEFAULT_BRIDGE_RUN)
    assert cc.STAGE_RUNS['dev_eval'] == f"{fte_chain.DEFAULT_BRIDGE_RUN}_dev"
    assert set(cc.STAGE_RUNS) >= {'chain', 'deployment_fit', 'cache_features',
                                  'train_pilot', 'train_full', 'replay',
                                  'closed_loop_train', 'dev_eval', 'relabel'}


# ------------------------------------------- plan 5.C / 4.3 new stage helpers

def test_perturbation_grid_is_the_plans_four_levels():
    from research.skill_recovery.teacher_feature_bridge import PERTURBATION_LEVELS_MM
    assert PERTURBATION_LEVELS_MM == (0, 2, 5, 10)


def test_perturbation_is_seeded_per_cell_and_identity_at_zero():
    import numpy as np
    from research.skill_recovery.teacher_feature_bridge import perturb_replay_actions
    actions = np.zeros((6, 2))
    actions[0, 0] = 0.1
    same = perturb_replay_actions(actions, level_mm=5, episode_tag='e1')
    again = perturb_replay_actions(actions, level_mm=5, episode_tag='e1')
    other = perturb_replay_actions(actions, level_mm=5, episode_tag='e2')
    assert np.array_equal(same, again), 'a cell must be reproducible'
    assert not np.array_equal(same, other), 'episodes must not share noise'
    assert np.array_equal(
        perturb_replay_actions(actions, level_mm=0, episode_tag='e1'), actions)
    assert not np.array_equal(actions, same), 'level>0 must move something'
    with pytest.raises(ValueError):
        perturb_replay_actions(actions, level_mm=-1, episode_tag='e1')


def test_perturbation_summary_counts_only_measured_cells():
    from research.skill_recovery.teacher_feature_bridge import summarize_perturbation
    cells = {
        'a|0': {'level_mm': 0, 'success': True,
                'realized_mean_abs_offset_mm': 0.0},
        'a|2': {'level_mm': 2, 'success': False,
                'realized_mean_abs_offset_mm': 1.7}}
    summary = summarize_perturbation(cells, [0, 2, 5, 10])
    assert set(summary) == {'0', '2'}, 'unmeasured levels stay absent'
    assert summary['0']['successes'] == 1 and summary['2']['successes'] == 0
    assert summary['2']['mean_abs_offset_mm'] == 1.7


def test_resident_parameter_split_is_measured_by_module_name():
    """Plan 4.3 needs residency counted, never asserted."""
    import torch
    from research.skill_recovery.teacher_feature_bridge import module_parameter_split
    module = torch.nn.ModuleDict({
        'model_downloader': torch.nn.Linear(4, 4),
        'noise_estimator': torch.nn.Linear(8, 8)})
    split = module_parameter_split(module)
    assert set(split) == {'model_downloader', 'noise_estimator'}
    assert split['noise_estimator'] == 8 * 8 + 8
    assert sum(split.values()) == sum(p.numel() for p in module.parameters())


def test_a_resident_denoiser_blocks_the_lightweight_claim():
    resident = {'model_downloader': 100, 'noise_estimator': 900}
    conditioning = sum(count for name, count in resident.items()
                       if 'downloader' in name or 'cond' in name)
    denoiser = sum(count for name, count in resident.items()
                   if 'estimator' in name or 'transformer' in name)
    assert conditioning == 100 and denoiser == 900
    assert ('not_supported_yet' if denoiser > 0 else 'measured') == 'not_supported_yet'


# ------------------------------------------------------- plan E1 diagnostic

def _synthetic_diagnostic_run(tmp_path):
    """A cache whose targets ARE a function of the state, so a fit MUST happen."""
    import numpy as np
    run = tmp_path / 'diag'
    run.mkdir()
    horizon = 6
    rows = 24
    driver = np.random.default_rng(3).normal(size=(rows, 2)).astype(np.float32)
    state = np.zeros((rows, 8), dtype=np.float32)
    state[:, 0], state[:, 1] = driver[:, 0], driver[:, 1]
    state[:, 2:] = np.random.default_rng(4).normal(size=(rows, 6)).astype(
        np.float32)
    target = np.repeat(driver[:, None, :], horizon, axis=1)
    np.savez_compressed(run / 'TRUTH_STATE_PAIRS.npz', state=state,
                        target=target,
                        meta_episode=np.asarray([f'ep{k // 8}' for k in
                                                 range(rows)]),
                        meta_anchor=np.arange(rows, dtype=np.int32))
    names = ['dxy', 'yaw_error_deg'] + [f'joint_{index}' for index in range(6)]
    (run / 'TRUTH_STATE_MANIFEST.json').write_text(json.dumps(
        {'schema': 'truth-state-pairs-v1',
         'episodes': {f'ep{k}': {'episode_id': f'ep{k}000'} for k in range(3)},
         'state_names': names, 'horizon': horizon}), encoding='utf-8')
    (run / 'ACTION_STATS.json').write_text(json.dumps(
        {'schema': 'fte-action-stats-v1',
         'action': {'min': [-0.5, -0.5], 'max': [0.5, 0.5]}}), encoding='utf-8')
    return run


def test_truth_state_diagnostic_actually_fits_a_learnable_ceiling(tmp_path):
    from research.skill_recovery import truth_state_diagnostic as tsd
    run = _synthetic_diagnostic_run(tmp_path)
    payload = tsd.fit(run=run, device='cpu', updates=900, batch=12)

    learned = payload['learned_head_fit_screen']
    baseline = payload['constant_baseline_same_targets']
    assert 'lane_l2_p95_mm' in learned and 'lane_l2_p95_mm' in baseline
    assert learned['lane_l2_p95_mm'] < baseline['lane_l2_p95_mm'] / 3.0, (
        'a head with privileged state must fit targets that are a function of '
        'that state; if this fails the normalization or training path is broken')
    assert payload['updates_done'] == 900
    assert payload['windows'] == 24
    assert payload['privileged_input'] is True
    assert payload['deployment_claim'] is False
    assert payload['privileged_columns'] == ['dxy', 'yaw_error_deg']
    assert len(payload['observable_columns']) == 6
    assert 'fit screen' in payload['metrics_scope']
    assert (run / 'TRUTH_STATE_DIAGNOSTIC.json').is_file()


def test_truth_state_diagnostic_refuses_without_a_cache(tmp_path):
    from research.skill_recovery import truth_state_diagnostic as tsd
    run = tmp_path / 'empty'
    run.mkdir()
    with pytest.raises(SystemExit, match='collect'):
        tsd.fit(run=run, device='cpu')


def test_state_columns_cannot_drift_silently():
    import numpy as np
    from research.skill_recovery.truth_state_diagnostic import state_from_truth
    names, first = state_from_truth({'dxy': 0.2, 'yaw_error_deg': 1.0},
                                   np.zeros(6), None)
    assert names[:2] == ['dxy', 'yaw_error_deg']
    assert names[-1] == 'joint_5'
    # a later snapshot missing a frozen column must raise, not shift the frame
    with pytest.raises(ValueError, match='absent'):
        state_from_truth({'dxy': 0.1}, np.zeros(6), names)


def test_boundary_pairs_require_a_full_real_horizon():
    from research.skill_recovery.truth_state_diagnostic import boundary_pairs
    assert boundary_pairs(20) == [0, 6, 12]
    assert boundary_pairs(6) == [0]
    assert boundary_pairs(5) == []


# --------------------------------- BAT surface contract (launch <-> resume)

def _bat_body(path):
    return path.read_text(encoding='ascii')


def _dispatched(body):
    """(module, subcommand) pairs a BAT runs.

    The cycle_control resume step is ignored - it is the marker consumer that
    only a resume entry has - and a flag is not a subcommand.
    """
    pairs = set()
    for match in re.finditer(
            r'-m\s+(research\.skill_recovery\.\w+)(?:\s+([\w-]+))?', body):
        module, token = match.group(1), match.group(2) or ''
        if token.startswith('-'):
            token = ''
        if module.endswith('cycle_control'):
            continue
        pairs.add((module, token))
    return pairs


def test_every_launch_bat_has_a_paired_resume_bat_with_the_same_cap():
    """A stage you can launch but cannot resume is exactly the original bug.

    The cap must match too: a resume carrying a different --cap-hours would
    re-freeze the authorization and quietly buy extra GPU time.
    """
    root = cc.ROOT
    launches = sorted(root.glob('Launch_FTE_*.bat'))
    assert len(launches) >= 12, f'only {len(launches)} launch BATs found'
    for launch in launches:
        resume = root / ('Resume_FTE_' + launch.name[len('Launch_FTE_'):])
        assert resume.is_file(), f'{launch.name} has no paired resume entry'
        launch_body, resume_body = _bat_body(launch), _bat_body(resume)

        assert 'cycle_control resume' in resume_body, (
            f'{resume.name} dispatches without consuming the pause marker, so '
            'it would die in check_authorization: STOP present')
        assert '--note' in resume_body, f'{resume.name} records no resume note'
        assert 'if errorlevel 1 goto :failed' in resume_body, (
            f'{resume.name} dispatchs even when the resume step refused')

        stage = re.search(r'resume --stage (\S+)', resume_body)
        assert stage and stage.group(1) in cc.STAGE_RUNS, (
            f'{resume.name} resumes stage '
            f'{stage.group(1) if stage else None!r}, which cycle_control does '
            'not know - the STOP would be written where nobody looks')

        launch_caps = set(re.findall(r'--cap-hours\s+([0-9.]+)', launch_body))
        resume_caps = set(re.findall(r'--cap-hours\s+([0-9.]+)', resume_body))
        assert launch_caps == resume_caps, (
            f'{resume.name} cap {resume_caps} differs from {launch.name} cap '
            f'{launch_caps}: resuming would rewrite the budget authorization')

        assert _dispatched(resume_body) == _dispatched(launch_body), (
            f'{resume.name} dispatches {_dispatched(resume_body)} but '
            f'{launch.name} dispatches {_dispatched(launch_body)} - a resume '
            'must continue the same work, not a different stage')


# -------------------------------- plan 5.A per-camera BN statistic source

def test_camera_statistic_source_labels_the_two_arrangements():
    from research.skill_recovery.deployment_fit import camera_statistic_source
    mixed = camera_statistic_source(
        cameras=['cam_side', 'cam_top'], windows_per_forward=8,
        per_module={'encoder.bn': {'forwards': 4, 'max_input_batch': 16}})
    assert mixed['conclusion'] == 'mixed_camera_statistics'
    assert mixed['mixed_stream_modules'] == ['encoder.bn']

    isolated = camera_statistic_source(
        cameras=['cam_side', 'cam_top'], windows_per_forward=8,
        per_module={'bn_top': {'forwards': 4, 'max_input_batch': 8},
                    'bn_side': {'forwards': 4, 'max_input_batch': 8}})
    assert isolated['conclusion'] == 'camera_isolated_statistics'

    assert camera_statistic_source(cameras=['cam_top'], windows_per_forward=8,
                                   per_module={'bn': {'forwards': 1,
                                                      'max_input_batch': 8}}
                                   )['conclusion'] == 'single_camera_stream'
    unknown = camera_statistic_source(cameras=['cam_top'],
                                      windows_per_forward=8, per_module={})
    assert unknown['status'] == 'not_observed'
    assert 'unknown rather than validated' in unknown['note']


def test_bn_hooks_measure_the_real_input_batch_size():
    """The attribution must come from a hook on a live module, not a guess."""
    import torch
    from research.skill_recovery.deployment_fit import (
        BNModeHooks, camera_statistic_source)

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = torch.nn.BatchNorm2d(3)

        def forward(self, x):
            return self.bn(x)

    model = Encoder()
    model.train()
    hooks = BNModeHooks(model)
    # 8 windows x 2 cameras folded into the batch dimension = one mixed forward
    model(torch.zeros(16, 3, 2, 2))
    record = hooks.take()
    hooks.remove()

    assert record['per_module']['bn']['max_input_batch'] == 16
    assert record['per_module']['bn']['forwards'] == 1
    assert record['bn_batch_observations'] == 1, 'train-mode BN must be observed'
    source = camera_statistic_source(cameras=['cam_side', 'cam_top'],
                                     windows_per_forward=8,
                                     per_module=record['per_module'])
    assert source['conclusion'] == 'mixed_camera_statistics'

    model.eval()
    hooks = BNModeHooks(model)
    model(torch.zeros(8, 3, 2, 2))
    record = hooks.take()
    hooks.remove()
    assert record['bn_eval_observations'] == 1
    assert camera_statistic_source(cameras=['cam_side', 'cam_top'],
                                   windows_per_forward=8,
                                   per_module=record['per_module']
                                   )['conclusion'] == 'camera_isolated_statistics'


# -------------------------------- plan 5.C trajectory artifacts (CPU stubs)

class _StubModel:
    def body(self, name):
        return type('B', (), {'id': 1})()

    geom_bodyid = [0, 1, 2]


class _StubData:
    ncon = 0
    contact = []


class _StubEnv:
    """dxy shrinks per step; terminated is derived from the same predicate the
    rollout checks, so the guard at rollout.py:292 cannot fire on the stub."""

    model = _StubModel()
    data = _StubData()

    def __init__(self):
        self.step_count = 0

    def _dxy(self):
        return max(0.0, 0.08 - 0.015 * self.step_count)

    def _observation(self):
        dxy = self._dxy()
        return {'cam_top': np.full((4, 4, 3), self.step_count % 255, np.uint8),
                'cam_side': np.zeros((4, 4, 3), np.uint8),
                'dxy': dxy, 'yaw_error_deg': 0.0,
                'block_yaw': 0.0, 'target_yaw': 0.0,
                'block_xy': np.zeros(2), 'target_xy': np.zeros(2),
                'ee_xy': np.zeros(2), 'joint_state': np.zeros(6)}

    def step(self, action):
        self.step_count += 1
        return (self._observation(), 0.0,
                self._dxy() <= 0.015, False, {})


class _StubBackend:
    device = type('D', (), {'type': 'cpu'})()
    ee = 2

    def __init__(self):
        import torch
        self.torch = torch
        self.env = _StubEnv()

    def reset(self, condition, seed):
        return self.env._observation()

    def truth(self, observation):
        return {key: value for key, value in observation.items()
                if key not in ('cam_top', 'cam_side')}


class _StubServer:
    def __init__(self, shape=(6, 2)):
        self.shape = shape

    def synchronize(self):
        return None

    def chunk(self, window):
        assert len(window) == 2, 'the two-frame serving contract is fixed'
        return np.zeros(self.shape, dtype=np.float32)


def test_closed_loop_trajectory_records_the_planned_few_frames():
    from research.skill_recovery.rollout import trajectory

    row, arrays = trajectory(_StubBackend(), _StubServer(), condition={'id': 'home'},
                             reset_seed=1, inference_seed=2, mode='h6',
                             horizon=6, executed_length=6,
                             record_images=True, max_steps=50)
    assert row['success'] is True
    assert 'cam_top_subsampled' in arrays, (
        'plan 5.C asks for a few images per episode; the flag was not plumbed')
    assert arrays['cam_top_subsampled'].shape[-1] == 3
    assert len(arrays['dxy']) == len(arrays['yaw_error_deg'])

    _row, quiet = trajectory(_StubBackend(), _StubServer(), condition={'id': 'home'},
                             reset_seed=1, inference_seed=2, mode='h6',
                             horizon=6, executed_length=6,
                             record_images=False, max_steps=50)
    assert 'cam_top_subsampled' not in quiet, \
        'record_images=False must not smuggle frames into the artifact'


def test_trajectory_rejects_a_mis_shaped_student_chunk():
    from research.skill_recovery.rollout import trajectory
    with pytest.raises(ValueError, match='mis-shaped|non-finite'):
        trajectory(_StubBackend(), _StubServer(shape=(16, 2)),
                   condition={'id': 'home'}, reset_seed=1, inference_seed=2,
                   mode='h6', horizon=6, executed_length=6, max_steps=10)


# ------------------- dev reset screening: the contact clause that killed the
# ------------------- 2026-10-08 chain at dev_eval

BLOCK_GEOM, TABLE_GEOM, EE_GEOM = 5, 1, 2
BLOCK_BODY, TABLE_BODY, EE_BODY = 9, 0, 7


class _ScreenModel:
    geom_bodyid = {BLOCK_GEOM: BLOCK_BODY, TABLE_GEOM: TABLE_BODY,
                   EE_GEOM: EE_BODY}

    def body(self, name):
        assert name == 'T_block', name
        return type('B', (), {'id': BLOCK_BODY})()


class _Contact:
    def __init__(self, geom1, geom2):
        self.geom1, self.geom2 = geom1, geom2


def _screen_backend(grasp_every_seed=False):
    """Block always touches the table; touches the EE on some seeds only.

    The old any-contact clause rejected every one of these seeds, so 20 valid
    dev resets could never be materialized - which is exactly how the 2026-10-08
    chain died at dev_eval.
    """
    from types import SimpleNamespace

    class Env:
        model = _ScreenModel()

        def __init__(self):
            self.data = SimpleNamespace()

    class Backend:
        ee = EE_BODY

        def __init__(self):
            self.env = Env()

        def reset(self, condition, seed):
            contacts = [_Contact(BLOCK_GEOM, TABLE_GEOM)]
            if grasp_every_seed or seed % 4 == 0:
                contacts.append(_Contact(BLOCK_GEOM, EE_GEOM))
            self.env.data.ncon = len(contacts)
            self.env.data.contact = contacts
            return {'seed': seed}

        def truth(self, observation):
            return {'dxy': 0.05, 'yaw_error_deg': 20.0}

    return Backend()


def test_table_contact_does_not_invalidate_a_dev_reset():
    from research.skill_recovery.rollout import materialize_dev_resets

    payload = materialize_dev_resets(_screen_backend(), count=5,
                                     base_seed=20261301, max_probe=60)
    assert payload['count'] == 5
    assert all(row['seed'] % 4 != 0 for row in payload['resets']), (
        'a block already grasped at reset is an invalid start and must be '
        'substituted out')
    for row in payload['resets']:
        assert row['block_other_contacts'] >= 1, (
            'accepted resets still carry table contacts by construction; a '
            'screen that rejects those can never fill 20 resets')
    assert payload['substituted'], 'grasped starts must be reported, not hidden'
    for row in payload['substituted']:
        assert row['block_ee_contacts'] >= 1
    assert 'block-end-effector' in payload['validity_rule']


def test_screening_still_refuses_when_no_reset_can_be_valid():
    from research.skill_recovery.rollout import materialize_dev_resets
    with pytest.raises(RuntimeError, match='could not materialize'):
        materialize_dev_resets(_screen_backend(grasp_every_seed=True), count=5,
                               base_seed=20261301, max_probe=40)


def test_screening_refuses_the_registered_evaluation_base():
    from research.skill_recovery.common import FINAL_EVAL_RESET_BASE
    from research.skill_recovery.rollout import materialize_dev_resets
    with pytest.raises(ValueError, match='must not reuse'):
        materialize_dev_resets(_screen_backend(), count=2,
                               base_seed=FINAL_EVAL_RESET_BASE)
