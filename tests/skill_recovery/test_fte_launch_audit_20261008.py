"""Regressions found by exercising the actual chain and checkpoint paths."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from research.skill_recovery import common, teacher_feature_bridge as bridge
from research.skill_recovery.fte_chain import Chain


def test_chain_executes_and_rechecks_gate_on_reentry(tmp_path, monkeypatch):
    chain = Chain(tmp_path / 'chain', user_note='test')
    gate = {'pass': False}
    calls = []
    monkeypatch.setattr(chain, '_plan', lambda: [
        {'name': 'pilot', 'command': '', 'run_dir': '',
         'gate': lambda _: ('PASS', 'ok') if gate['pass'] else ('FAIL', 'underfit')},
        {'name': 'full', 'command': '', 'run_dir': ''}])
    monkeypatch.setattr(chain, '_dispatch', lambda s: (calls.append(s['name']) or 'COMPLETE', {}))
    assert chain.run()['status'] == 'underfit'
    assert chain.run()['status'] == 'underfit'
    assert calls == ['pilot'], 'reentry cannot bypass a failed pilot gate'
    gate['pass'] = True
    assert chain.run()['status'] == 'CHAIN_COMPLETE'
    assert calls == ['pilot', 'full']


def test_actual_plan_can_commit_stage_records(tmp_path, monkeypatch):
    from research.skill_recovery import fte_chain
    for name in ('gate_deployment_route', 'gate_pilot_fit', 'gate_replay', 'gate_train_state_ability'):
        monkeypatch.setattr(fte_chain, name, lambda _: ('PASS', 'test receipt'))
    chain = Chain(tmp_path / 'actual_chain', user_note='test')
    monkeypatch.setattr(chain, '_dispatch', lambda _: ('COMPLETE', {}))
    state = chain.run()
    assert state['status'] == 'CHAIN_COMPLETE'
    assert sum(r['status'] == 'COMPLETE' for r in state['stages']) == 8


def make_training_run(run):
    run.mkdir()
    config = {'head': {'hidden': 16}, 'seed': 6101,
              'training': {'lr': .0003, 'weight_decay': 0., 'beta_normalized': .02,
                           'pilot': {'updates': 20, 'batch': 8, 'windows': 12},
                           'full': {'updates': 20, 'batch': 8}},
              'working_thresholds': {'coord_mae_mm': 2., 'l2_p95_mm': 5.}}
    config['config_digest'] = bridge.bridge_config_digest(config)
    common.write_json(run / 'BRIDGE_CONFIG.json', config)
    common.write_json(run / 'ACTION_STATS.json', {'action': {'min': [-1., -1.], 'max': [1., 1.]}})
    rng = np.random.default_rng(11)
    z = rng.normal(size=(18, 4)).astype('float32')
    labels = np.repeat((z[:, :2] * .01)[:, None, :], 6, axis=1)
    common.atomic_npz(run / 'features.npz', z=z, labels=labels, anchors=np.arange(18))
    common.write_json(run / 'FEATURES_MANIFEST.json', {
        'feature_dim': 4, 'episodes': {'test': {
            'file': 'features.npz', 'split': 'train', 'condition': 'home',
            'sha256': common.sha256_file(run / 'features.npz')}}})
    return run


def test_pause_resume_matches_continuous_training_and_full_has_own_pointer(tmp_path):
    torch.set_num_threads(1)
    continuous = make_training_run(tmp_path / 'continuous')
    resumed = make_training_run(tmp_path / 'resumed')
    bridge.train_head(run=continuous, stage='pilot', device='cpu')
    first = bridge.train_head(run=resumed, stage='pilot', device='cpu', limit=7)
    assert first['updates_done'] == 7 and first['status'] == 'PARTIAL'
    prior = bridge.selected_head_checkpoint(resumed)
    bridge.train_head(run=resumed, stage='pilot', device='cpu')
    a = torch.load(bridge.selected_head_checkpoint(continuous), weights_only=False)
    b = torch.load(bridge.selected_head_checkpoint(resumed), weights_only=False)
    assert a['step'] == b['step'] == 20
    assert a['sampler_cursor'] == b['sampler_cursor']
    assert a['extra']['sampler_order'] == b['extra']['sampler_order']
    assert all(torch.equal(a['head'][k], b['head'][k]) for k in a['head'])
    assert prior.is_file(), 'the last valid checkpoint must survive a new commit'
    pilot_sha = common.sha256_file(resumed / 'HEAD_POINTER_PILOT.json')
    bridge.train_head(run=resumed, stage='full', device='cpu', limit=3)
    assert common.sha256_file(resumed / 'HEAD_POINTER_PILOT.json') == pilot_sha
    assert (resumed / 'HEAD_POINTER_FULL.json').is_file()


def test_npz_atomic_commit_and_unit_checksum(tmp_path):
    run = tmp_path / 'units'
    arrays = {'action': np.arange(12).reshape(6, 2)}
    common.episode_unit(run, 'replay', 'e1', row={'success': True}, arrays=arrays)
    row, loaded = common.episode_unit(run, 'replay', 'e1')
    assert row['success'] and np.array_equal(loaded['action'], arrays['action'])
    assert not list(run.rglob('*.tmp.npz')), 'numpy must not append a hidden extension'
    next(run.rglob('*.npz')).write_bytes(b'broken')
    with pytest.raises(ValueError, match='drift'):
        common.episode_unit(run, 'replay', 'e1')


def test_bn_hooks_accept_historical_compact_wrapper():
    from research.skill_recovery.deployment_fit import BNModeHooks, _set_bn_only
    class Wrapper:
        MODULES = ('backbone',)
        backbone = torch.nn.Sequential(torch.nn.BatchNorm2d(3), torch.nn.Dropout())
    model = Wrapper()
    model.backbone.eval()
    hooks = BNModeHooks(model)
    _set_bn_only(model, True)
    model.backbone(torch.randn(2, 3, 4, 4))
    counts = hooks.take()
    assert counts['bn_batch_observations'] == 1
    assert not model.backbone[1].training
    hooks.remove()


def test_stage_budget_preserves_aggregate_and_individual_limits(tmp_path):
    run = tmp_path / 'budgets'
    first = common.StageBudget(run, 'cache', 1, 'config', 'user', 'cache')
    first.charge('unit', 1200)
    pilot = common.StageBudget(run, 'pilot', 1, 'config', 'user', 'train')
    assert pilot.inner.state['spent_seconds'] == 0
    assert pilot.state['spent_seconds'] == 1200
    pilot.charge('update', 300)
    again = common.StageBudget(run, 'cache', 1, 'config', 'user', 'cache')
    assert again.inner.remaining() == 2400
    assert again.state['spent_seconds'] == 1500
    with pytest.raises(PermissionError, match='frozen'):
        common.StageBudget(run, 'cache', 2, 'config', 'user', 'cache')


def test_live_owner_survives_stale_heartbeat_and_refuses_resume(tmp_path):
    from research.skill_recovery import cycle_control
    run = tmp_path / 'owner'
    with common.worker_session(run, stage='test'):
        common.write_json(run / 'heartbeat.json', {'status': 'RUNNING'})
        import os
        os.utime(run / 'heartbeat.json', (1, 1))
        assert common.owner_alive(run)
        cycle_control.request_pause(run, stage='test')
        with pytest.raises(SystemExit, match='still RUNNING'):
            cycle_control.resume(run, stage='test', note='too early')
    assert cycle_control.resume(run, stage='test', note='after exit')['ok']


def test_deployment_route_is_bound_to_actual_diagnosis(tmp_path):
    from research.skill_recovery.fte_chain import gate_deployment_route
    chain = Chain(tmp_path / 'chain', user_note='test', fit_run=str(tmp_path / 'fit'))
    common.write_json(tmp_path / 'fit/DEPLOYMENT_FIT_DIAGNOSIS.json', {'status': 'COMPLETE'})
    assert gate_deployment_route(chain)[0] == 'WAIT'
    common.write_json(chain.run_dir / 'A_ROUTE_DECISION.json', {
        'route': 'FTE_BRIDGE', 'reason': 'no deployment-safe repair supported',
        'diagnosis_sha256': common.sha256_file(tmp_path / 'fit/DEPLOYMENT_FIT_DIAGNOSIS.json')})
    assert gate_deployment_route(chain)[0] == 'PASS'
    common.write_json(tmp_path / 'fit/DEPLOYMENT_FIT_DIAGNOSIS.json', {'status': 'changed'})
    assert gate_deployment_route(chain)[0] == 'FAIL'


def test_detached_dispatch_preserves_exact_module_arguments(tmp_path, monkeypatch):
    import subprocess
    run = tmp_path / 'dispatch'
    observed = []
    def dispatch(command, **kwargs):
        observed.append(command)
        request = common.read_json(Path(command[-1]))
        assert request['module'] == 'research.skill_recovery.fte_chain'
        assert request['args'][-1] == 'user authorized this exact chain'
        return type('Result', (), {'stdout': '12345\n'})()
    monkeypatch.setattr(subprocess, 'run', dispatch)
    assert common.detach_entry('research.skill_recovery.fte_chain',
        ['run', '--chain-run', str(run), '--user-note', 'user authorized this exact chain', '--detach'], run)
    assert 'fte_detach.ps1' in observed[0][-3]
    assert common.read_json(run / 'DISPATCH.json')['pid'] == 12345


def test_runtime_repair_preserves_original_and_refuses_unverified_drift(tmp_path, monkeypatch):
    run = tmp_path / 'repair'
    original = {'source': 'old'}
    common.write_json(run / 'RUNTIME_SOURCE_IDENTITY.json', original)
    proof = tmp_path / 'verification.json'
    common.write_json(proof, {'passed': True})
    monkeypatch.setattr(common, 'runtime_source_identity', lambda: {'source': 'new'})
    with pytest.raises(SystemExit, match='drift'):
        common.verify_runtime_source(run, {'source': 'new'})
    common.append_runtime_repair(run, reason='targeted runtime defect',
                                user_authorization='user said continue and fix', verification_file=proof)
    assert common.read_json(run / 'RUNTIME_SOURCE_IDENTITY.json') == original
    common.verify_runtime_source(run, {'source': 'new'})
    common.write_json(proof, {'passed': False})
    with pytest.raises(SystemExit, match='verification drift'):
        common.verify_runtime_source(run, {'source': 'new'})


def test_windows_atomic_replace_retries_transient_reader_lock(tmp_path, monkeypatch):
    source, target = tmp_path/'tmp', tmp_path/'json'
    source.write_text('complete')
    actual_replace = common.os.replace
    calls = []
    def transient(old, new):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError('reader holds delete-sharing lock')
        actual_replace(old, new)
    monkeypatch.setattr(common.os, 'replace', transient)
    monkeypatch.setattr(common.time, 'sleep', lambda _: None)
    common.atomic_replace(source, target)
    assert len(calls) == 3 and target.read_text() == 'complete'


def test_chain_reconciles_complete_eval_without_loading_models(tmp_path, monkeypatch):
    run = tmp_path/'dev'
    rows = {}
    for name in ('fte6','old_bc','teacher'):
        row = {'condition':'home','reset_seed':1,'success':False,'valid':True}
        common.episode_unit(run,'dev_eval',f'{name}|home|1|h6',row=row,
                            arrays={'action':np.zeros((6,2))})
        rows[name] = [row]
    common.write_json(run/'DEV_CLOSED_LOOP.json', {'rows':rows,'mode':'h6'})
    chain = Chain(tmp_path/'chain', user_note='test', resets=1)
    import subprocess
    monkeypatch.setattr(subprocess,'Popen',lambda *a,**kw: (_ for _ in ()).throw(
        AssertionError('must not start a model for committed results')))
    status, detail = chain._dispatch({'name':'dev_eval','run_dir':str(run)})
    assert status == 'COMPLETE' and detail['reconciled_committed_result']
