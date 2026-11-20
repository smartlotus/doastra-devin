"""F2 tests: the conditioning freeze must be measurable, and every gate must be able to go red."""
from pathlib import Path
import copy
from types import SimpleNamespace
import numpy as np
import pytest
from research.execution_split import config, control, worker
from research.g2_diagnostic import runner
from research.g2_revalidation import worker as observed
from research.skill_recovery import common, rollout
from research.p1_closeout.contract import digest

CHECK_SEEDS = [20274001 + k for k in range(20)]
POOL_SEEDS = [20278001 + k for k in range(20)]


def pool(base):
    return {'base_seed': base, 'resets': [{'seed': base + k, 'initial_state_sha256': f'h{k}'}
                                          for k in range(20)]}


def fixture_cfg(tmp_path):
    rollout_pool = pool(20278001)
    source = tmp_path / 'f1run' / 'RESETS_MATERIALIZED.json'
    source.parent.mkdir(parents=True, exist_ok=True)
    common.write_json(source, rollout_pool)
    cfg = {'digest': 'f2-root', 'train_seeds': [6101, 6102],
           'diagnostic': {'train_seeds': [6101, 6102], 'arms': list(config.ARMS), 'states': 20,
                          'episodes': 20, 'rms_mm': 2., 'reset_payload': pool(20274001),
                          'noise_streams': {'a': 91001, 'b': 91002}, 'cap_hours': 0.5},
           'revalidation': {'budget_per_model_hours': .5, 'rgb_min_dynamic_range': 2,
                            'initial_action_tolerance_mm': .1,
                            'golden_actions': {str(seed): {str(k): [0., 0.] for k in CHECK_SEEDS}
                                               for seed in (6101, 6102)},
                            'upstream_manifest': {}},
           'feedback': {'reference_result': str(source), 'reference_sha256': common.sha256_file(source)},
           'inputs': {}}
    cfg['split'] = {'block': config.BLOCK, 'rollout_payload': rollout_pool,
                    'anchors': {'source_run': str(tmp_path / 'f1run'), 'arms': list(config.ANCHOR_ARMS),
                                'resets_sha256': common.sha256_file(source),
                                'source_contract_digest': 'f1-anchor'},
                    'decision': {key: 'rule ' + key for key in
                                 ('truncation_dominant', 'recency_dominant', 'both_contribute', 'unresolved')}}
    cfg['digest'] = digest({k: v for k, v in cfg.items() if k != 'digest'})
    return cfg


def anchor_child():
    child = {'digest': 'f1-child'}
    child['digest'] = digest(child)
    return child


def install_anchors(tmp_path, successes):
    """Write F1-shaped anchor units so config.anchor_rows runs its real verification path."""
    child = anchor_child()
    previous = SimpleNamespace(BASE=20278001, RUN=tmp_path / 'f1run',
                               load=lambda: {'digest': 'f1-anchor'},
                               effective_cfg=lambda cfg, payload=None: {'digest': 'f1', 'child': True},
                               model_cfg=lambda cfg, seed: child)
    for seed in (6101, 6102):
        run = tmp_path / 'f1run' / f'model_{seed}'
        for arm in config.ANCHOR_ARMS:
            for index, reset in enumerate(POOL_SEEDS):
                row = {'reset_seed': reset, 'valid': True, 'success': bool(successes[arm][index]),
                       'mode': 'h6' if arm == 'baseline_h6' else 'h1', 'generations': 1, 'wall_s': 1.,
                       'steps': 6, 'stage': 'complete', 'contract_digest': child['digest'],
                       'initial_state_sha256': f'h{reset - 20278001}'}
                common.episode_unit(run, 'diagnostic', f'{seed}|{arm}|{reset}', row=row,
                                    arrays={'test': np.zeros(1)})
    return previous


def arm_rows(cfg, count=20, successes=()):
    return [{'reset_seed': POOL_SEEDS[k], 'valid': True, 'success': k in successes, 'mode': 'h1',
             'contract_digest': cfg['digest'], 'train_seed': 6101, 'arm': config.ARM, 'stage': 'complete',
             'initial_state_sha256': f'h{k}', 'generations': 6, 'wall_s': 1.} for k in range(count)]


def test_rollout_cfg_binds_the_f1_pool_and_refuses_a_changed_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'RUN', tmp_path)
    cfg = fixture_cfg(tmp_path)
    bound = config.rollout_cfg(cfg)
    assert bound['diagnostic']['reset_payload']['base_seed'] == 20278001
    assert bound['diagnostic']['registered_initial_hashes']['20278001'] == 'h0'
    assert cfg['diagnostic']['reset_payload']['base_seed'] == 20274001, 'parity-check pool must stay'
    (tmp_path / 'f1run' / 'RESETS_MATERIALIZED.json').write_text('{"base_seed": 1, "resets": []}',
                                                                 encoding='utf-8')
    with pytest.raises(ValueError, match='changed since preparation'):
        config.rollout_cfg(cfg)


def test_finish_accepts_paired_anchors_and_reports_the_three_contrasts(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'RUN', tmp_path)
    monkeypatch.setattr(config, 'previous', install_anchors(
        tmp_path, {'baseline_h6': [1] * 13 + [0] * 7, 'baseline_h1': [1] * 2 + [0] * 18}))
    cfg = config.model_cfg(config.rollout_cfg(fixture_cfg(tmp_path)), 6101)
    run = tmp_path / 'model_6101'
    rows = {f'6101|{config.ARM}': arm_rows(cfg, successes={0, 1, 2, 3, 4, 5, 6, 7, 8})}
    for row in rows[f'6101|{config.ARM}']:
        row['train_seed'] = 6101; row['arm'] = config.ARM
        common.episode_unit(run, 'diagnostic', f"6101|{config.ARM}|{row['reset_seed']}", row=row,
                            arrays={'cam_top_sha256': np.asarray(
                                [f'w{index // config.BLOCK}' for index in range(row['generations'])], dtype='U8')})
    result = worker.finish(cfg, run, rows)['models']['6101']
    assert result['truncation_only_frozen_minus_h6']['difference_pp'] == pytest.approx(-20.0)
    assert result['recency_only_h1_minus_frozen']['difference_pp'] == pytest.approx(-35.0)
    assert result['total_h1_minus_h6_anchors']['difference_pp'] == pytest.approx(-55.0)
    assert result['freeze_evidence']['chunk_calls_mean'] == pytest.approx(6)
    assert result['freeze_evidence']['distinct_boundary_windows_mean'] == pytest.approx(1)
    assert result['freeze_evidence']['within_block_window_mismatches_total'] == 0


@pytest.mark.parametrize('defect', ('unfrozen_window', 'foreign_state', 'missing_unit', 'anchor_pairing'))
def test_finish_refuses_a_broken_freeze_and_unpaired_evidence(tmp_path, monkeypatch, defect):
    monkeypatch.setattr(config, 'RUN', tmp_path)
    monkeypatch.setattr(config, 'previous', install_anchors(
        tmp_path, {'baseline_h6': [1] * 13 + [0] * 7, 'baseline_h1': [1] * 2 + [0] * 18}))
    cfg = config.model_cfg(config.rollout_cfg(fixture_cfg(tmp_path)), 6101)
    run = tmp_path / 'model_6101'
    rows = arm_rows(cfg, successes={0, 1, 2, 3, 4, 5, 6, 7, 8})
    windows = [f'w{index // config.BLOCK}' for index in range(6)]
    for row in rows:
        row['train_seed'] = 6101; row['arm'] = config.ARM
        if defect == 'foreign_state':
            row['initial_state_sha256'] = 'not-the-f1-pool'
        if defect == 'missing_unit' and row['reset_seed'] == POOL_SEEDS[5]:
            continue
        common.episode_unit(run, 'diagnostic', f"6101|{config.ARM}|{row['reset_seed']}", row=row,
                            arrays={'cam_top_sha256': np.asarray(
                                [f'w{index}' for index in range(6)] if defect == 'unfrozen_window' else windows,
                                dtype='U8')})
    expectation = {'unfrozen_window': 'conditioning freeze failed', 'foreign_state': 'pinned F1 pool state',
                   'missing_unit': 'raw receipt mismatch', 'anchor_pairing': 'unavailable or changed'}
    if defect == 'anchor_pairing':
        for seed in (6101, 6102):
            for arm in config.ANCHOR_ARMS:
                for index, reset in enumerate(POOL_SEEDS):
                    saved = runner.verified_unit(tmp_path / 'f1run' / f'model_{seed}',
                                                 f'{seed}|{arm}|{reset}', anchor_child())
                    row = dict(saved[0]); row['initial_state_sha256'] = 'drifted'
                    common.episode_unit(tmp_path / 'f1run' / f'model_{seed}', 'diagnostic', f'{seed}|{arm}|{reset}',
                                        row=row, arrays=saved[1])
        with pytest.raises(ValueError, match='unavailable or changed'):
            worker.finish(cfg, run, {f'6101|{config.ARM}': rows})
        return
    with pytest.raises(ValueError, match=expectation[defect]):
        worker.finish(cfg, run, {f'6101|{config.ARM}': rows})


def test_probe_adds_no_noise_to_the_baseline_prefixed_arm():
    """A name that did not start with baseline would silently receive the X-direction perturbation."""
    from research.g2_diagnostic.runner import Probe
    class Server:
        def chunk(self, window): return np.ones((6, 2), dtype='float32')
    class Backend:
        ee = 1
        env = SimpleNamespace(model=SimpleNamespace(body=lambda _: SimpleNamespace(id=3)))
        truth = lambda self, obs: {'dxy': 0.5}
    spec = {'noise_streams': {'a': 1, 'b': 2}, 'rms_mm': 2.}
    probe = Probe(Server(), Backend(), config.ARM, spec, POOL_SEEDS[0])
    monkey = rollout
    original = monkey._contact_flags
    monkey._contact_flags = lambda *a: []
    try:
        value = probe.chunk([{'tick': 0}])
    finally:
        monkey._contact_flags = original
    assert np.array_equal(value, np.ones((6, 2), dtype='float32'))
    assert probe.events[-1]['applied'] is False


def test_decide_applies_the_registered_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'RUN', tmp_path)
    gate = fixture_cfg(tmp_path)['split']['decision']

    def model(primary, secondary):
        return {'truncation_only_frozen_minus_h6': {'difference_pp': primary},
                'recency_only_h1_minus_frozen': {'difference_pp': secondary}}
    assert worker.decide({'6101': model(-30, -5), '6102': model(-20, 0)}, gate)['reading'] \
        == 'truncation_dominant'
    assert worker.decide({'6101': model(0, -20), '6102': model(-5, -30)}, gate)['reading'] == 'recency_dominant'
    assert worker.decide({'6101': model(-12, -12), '6102': model(-10, -10)}, gate)['reading'] == 'both_contribute'
    assert worker.decide({'6101': model(5, 5), '6102': model(0, 0)}, gate)['reading'] == 'unresolved'
    assert worker.decide({'6101': model(-30, -5), '6102': model(-20, 0)}, gate)['automatic_additional_budget'] is False


def revision(tmp_path, *, accepted, contract, new, authorization='user instruction',
             budget_changed=False, scientific_inputs_changed=False, subdir='contract_runtime_revisions',
             target='research\execution_split\config.py', verification='{"status": "PASS"}'):
    vpath = tmp_path / 'VERIFICATION.json'
    vpath.parent.mkdir(parents=True, exist_ok=True)
    vpath.write_text(verification, encoding='utf-8')
    updated = dict(accepted); updated[target] = new
    path = tmp_path / subdir / '001.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    common.write_json(path, {'schema': 'execution-split-runtime-repair-v1', 'original_sources': accepted,
                             'old_sources': accepted, 'new_sources': updated, 'changed_paths': [target],
                             'contract_digest': contract, 'user_authorization': authorization,
                             'verification_file': str(vpath), 'verification_sha256': common.sha256_file(vpath),
                             'budget_changed': budget_changed, 'scientific_inputs_changed': scientific_inputs_changed})
    return [path], updated


def test_contract_chain_admits_orchestration_and_refuses_the_rest(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'RUN', tmp_path)
    accepted = {'research\execution_split\config.py': 'a', 'research\execution_split\worker.py': 'b'}
    cfg = {'digest': 'f2', 'runtime_sources': accepted}
    paths, admitted = revision(tmp_path, accepted=accepted, contract='f2', new='a2')
    assert config.accepted_sources(cfg) == admitted, 'the default reader must pick up its own chain'
    assert config.accepted_sources(cfg, paths) == admitted
    science, _ = revision(tmp_path / 'science', accepted=accepted, contract='f2', new='b2',
                          target='src\spatial\backend.py')
    with pytest.raises(ValueError, match='scientific or foreign'):
        config.accepted_sources(cfg, science)
    for name, overrides, expect in (('foreign contract', {'contract': 'other'}, 'append-only'),
                                    ('no user note', {'authorization': ''}, 'append-only'),
                                    ('budget raised', {'budget_changed': True}, 'append-only'),
                                    ('science raised', {'scientific_inputs_changed': True}, 'append-only')):
        arguments = {'contract': 'f2', 'new': 'a2'}
        arguments.update(overrides)
        forged, _ = revision(tmp_path / name, accepted=accepted, **arguments)
        with pytest.raises(ValueError, match=expect):
            config.accepted_sources(cfg, forged)
    edited, _ = revision(tmp_path / 'edited', accepted=accepted, contract='f2', new='a2')
    (tmp_path / 'edited' / 'VERIFICATION.json').write_text('{"status": "FAIL"}', encoding='utf-8')
    with pytest.raises(ValueError, match='verification changed'):
        config.accepted_sources(cfg, edited)
    worker_chain, _ = revision(tmp_path / 'other', accepted=accepted, contract='f2', new='a3',
                               subdir='runtime_revisions')
    assert config.accepted_sources(cfg) == admitted, 'the default reader must ignore the worker-chain entry'


def test_verify_child_accepts_complete_units_and_refuses_a_gap(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'RUN', tmp_path)
    monkeypatch.setattr(config, 'previous', install_anchors(
        tmp_path, {'baseline_h6': [1] * 13 + [0] * 7, 'baseline_h1': [1] * 2 + [0] * 18}))
    cfg = fixture_cfg(tmp_path)
    job = config.model_cfg(config.rollout_cfg(cfg), 6101)
    child = tmp_path / 'model_6101'
    for entry in job['diagnostic']['reset_payload']['resets']:
        row = {'reset_seed': entry['seed'], 'valid': True, 'success': False,
               'contract_digest': job['digest'], 'initial_state_sha256': entry['initial_state_sha256']}
        common.episode_unit(child, 'diagnostic', f"6101|{config.ARM}|{entry['seed']}", row=row,
                            arrays={'test': np.zeros(1)})
    control.verify_child(cfg, child, 6101)
    import hashlib
    stem = hashlib.sha256(f'6101|{config.ARM}|{POOL_SEEDS[3]}'.encode('utf-8')).hexdigest()
    victim = child / 'units' / 'diagnostic' / f'{stem}.json'
    assert victim.is_file(), 'the red control must delete a real committed unit'
    victim.unlink()
    with pytest.raises(ValueError, match='incomplete or invalid'):
        control.verify_child(cfg, child, 6101)


def test_real_rollout_loop_freezes_the_window_within_each_block_only(tmp_path, monkeypatch):
    """End to end through runner.execute: within a block the frames repeat, across blocks they must differ."""
    import spatial.backend
    monkeypatch.setattr(config, 'RUN', tmp_path)
    monkeypatch.setattr(config, 'previous', install_anchors(
        tmp_path, {'baseline_h6': [1] * 13 + [0] * 7, 'baseline_h1': [1] * 2 + [0] * 18}))
    cfg = fixture_cfg(tmp_path)

    class Backend:
        def __init__(self, *args):
            self.env = self; self.ee = 2; self.tick = 0
            self.device = SimpleNamespace(type='cpu')
            self.torch = SimpleNamespace(manual_seed=lambda _: None, cuda=SimpleNamespace(
                is_available=lambda: False, manual_seed_all=lambda _: None))
            self.model = SimpleNamespace(body=lambda _: SimpleNamespace(id=1))

        def reset(self, condition, seed):
            self.tick = 0; return self.obs()

        def obs(self):
            image = np.clip(np.arange(192, dtype='uint8').reshape(8, 8, 3) + self.tick * 7, 0, 255)
            return {'tick': self.tick, 'cam_top': image, 'cam_side': image.copy()}

        def step(self, action):
            self.tick += 1; return self.obs(), 0, self.done(), False, {}

        def done(self):
            return self.tick == 20

        def truth(self, obs):
            win = obs['tick'] == 20
            return {'dxy': .01 if win else .1, 'yaw_error_deg': 0 if win else 8, 'block_yaw': 0 if win else .14,
                    'target_yaw': 0, 'block_xy': np.zeros(2), 'target_xy': np.ones(2) * .1,
                    'ee_xy': np.zeros(2), 'joint_state': np.zeros(5)}

        def close(self): pass
        max_steps = 1000

    seen = []

    class Server:
        def __init__(self):
            self.teacher = SimpleNamespace(conditioning=lambda window: np.ones(2, dtype='float32'))

        def chunk(self, window):
            seen.append(int(window[-1]['tick']))
            self.teacher.conditioning(window)
            return np.zeros((6, 2), dtype='float32')

        def synchronize(self): pass
        def close(self): pass

    monkeypatch.setattr(spatial.backend, 'RealBackend', Backend)
    monkeypatch.setattr(observed, 'ResetGuard', lambda backend, digest: backend)
    monkeypatch.setattr(runner, 'ResetGuard', lambda backend, digest: backend)
    monkeypatch.setattr(observed.long_term, 'fte_server', lambda cfg, seed: Server())
    monkeypatch.setattr(rollout, '_contact_flags', lambda *args: [])

    run = tmp_path / 'model_6101'
    result = worker.execute(cfg, run, 6101)
    assert result['status'] == 'COMPLETE' and result['total_episodes'] == 20
    assert seen and seen[0] == 0

    row, arrays = runner.verified_unit(run, f'6101|{config.ARM}|{POOL_SEEDS[0]}',
                                       config.model_cfg(config.rollout_cfg(cfg), 6101))
    windows = [str(value) for value in np.asarray(arrays['cam_top_sha256'])]
    calls = len(windows)
    blocks = (calls + config.BLOCK - 1) // config.BLOCK
    assert calls == row['steps'] == 20, 'the arm must replan every step like h1'
    assert row['generations'] == 20, 'query count must equal h1, not h6'
    assert all(windows[index] == windows[(index // config.BLOCK) * config.BLOCK] for index in range(calls)), \
        'the conditioning window must be frozen inside its block'
    assert len({windows[(index // config.BLOCK) * config.BLOCK] for index in range(calls)}) == blocks > 1, \
        'windows must differ across blocks or the freeze assertion is vacuous'
    assert result['models']['6101']['freeze_evidence']['within_block_window_mismatches_total'] == 0
    assert result['models']['6101']['summary'][config.ARM]['count'] == 20


def test_prepare_persists_a_loadable_contract_that_validates(tmp_path, monkeypatch):
    """Guards the write path itself: a returned digest with no CONTRACT.json on disk cannot launch."""
    import json
    real = Path('plans/20261010_feedback_cycle/CONTRACT.json')
    f1 = json.loads(real.read_text(encoding='utf-8'))
    root = tmp_path / 'f1run'; root.mkdir()
    common.write_json(root / 'RESETS_MATERIALIZED.json', pool(20278001))
    common.write_json(root / 'RESULT.json', {'status': 'COMPLETE'})
    monkeypatch.setattr(config, 'PLAN', tmp_path / 'plan')
    monkeypatch.setattr(config, 'RUN', tmp_path / 'run')
    import research.feedback_cycle.config as real_previous
    monkeypatch.setattr(config, 'previous', SimpleNamespace(
        BASE=20278001, RUN=root, source_map=real_previous.source_map, load=lambda: f1,
        effective_cfg=lambda cfg, payload=None: {'digest': 'f1-child'},
        model_cfg=lambda cfg, seed: {'digest': 'f1-child'}))
    for seed in (6101, 6102):
        for arm in config.ANCHOR_ARMS:
            for index, reset in enumerate(POOL_SEEDS):
                row = {'reset_seed': reset, 'valid': True, 'success': False,
                       'contract_digest': 'f1-child', 'initial_state_sha256': f'h{index}',
                       'stage': 'endgame', 'generations': 3, 'wall_s': 1., 'steps': 20}
                common.episode_unit(root / f'model_{seed}', 'diagnostic', f'{seed}|{arm}|{reset}',
                                    row=row, arrays={'test': np.zeros(1)})
    cfg = config.prepare()
    assert (tmp_path / 'plan' / 'CONTRACT.json').is_file(), 'prepare must persist the contract'
    assert config.load() == cfg
    config.validate(cfg)
    readiness = common.read_json(tmp_path / 'plan' / 'READINESS.json')
    assert readiness['status'] == 'PREPARED_NOT_LAUNCHED' and readiness['episodes'] == 40
    assert readiness['new_simulation_states'] == 0 and readiness['anchor_units_rerun'] == 0
    monkeypatch.setattr(config, 'RUN', tmp_path / 'run2')
    common.write_json(tmp_path / 'run' / 'PIPELINE_STATE.json', {'status': 'READY'})
    monkeypatch.setattr(config, 'RUN', tmp_path / 'run')
    with pytest.raises(ValueError, match='cannot change a launched F2 run'):
        config.prepare()


def test_parent_payload_counts_committed_units_and_refuses_a_short_window(tmp_path, monkeypatch):
    """The aggregation that crashed a finished 40-episode run must be covered by a test that can go red."""
    monkeypatch.setattr(config, 'RUN', tmp_path)
    cfg = fixture_cfg(tmp_path)
    run = tmp_path / 'run'
    for seed in (6101, 6102):
        for index, reset in enumerate(POOL_SEEDS):
            common.episode_unit(run / f'model_{seed}', 'diagnostic', f'{seed}|{config.ARM}|{reset}',
                                row={'reset_seed': reset, 'valid': True, 'success': False,
                                     'contract_digest': 'x', 'stage': 'endgame'},
                                arrays={'test': np.zeros(1)})
    payload = control.parent_payload(cfg, run, {'6101': {}, '6102': {}}, {'reading': 'unresolved'})
    assert payload['total_episodes'] == 40
    assert payload['committed_units_per_model'] == {'6101': 20, '6102': 20}
    assert payload['anchor_episodes_rerun'] == 0 and payload['teacher_action_queries'] == 0
    assert payload['method_admitted'] is False and payload['scientific_comparison_qualified'] is True
    victim = sorted((run / 'model_6102' / 'units/diagnostic').glob('*.json'))[0]
    victim.unlink()
    with pytest.raises(ValueError, match='do not match the planned 20 per model'):
        control.parent_payload(cfg, run, {'6101': {}, '6102': {}}, {'reading': 'unresolved'})


def test_monitor_labels_the_f2_run_without_rewriting_any_state(tmp_path):
    from research.execution_split import monitor
    run = tmp_path / 'run'; child = run / 'model_6101'; child.mkdir(parents=True)
    common.write_json(run / 'PIPELINE_STATE.json', {'status': 'RUNNING', 'current_stage': 'model_6101',
                                                    'current_run': str(child),
                                                    'stages': {'model_6101': {'status': 'RUNNING',
                                                                              'log': str(child/'log.txt')}}})
    common.write_json(child / 'heartbeat.json', {'updated_utc': 'now', 'status': 'RUNNING',
                                                 'stage': 'G2 diagnostic 6101|baseline_lane0_frozen',
                                                 'episodes_done': 3, 'episodes_planned': 20})
    common.write_json(child / 'budget_ledger.json', {'spent_seconds': 60., 'cap_seconds': 1800.})
    before = sorted(str(p.relative_to(run)) for p in run.glob('**/*'))
    text = monitor.render(run)
    after = sorted(str(p.relative_to(run)) for p in run.glob('**/*'))
    assert 'F2' in text and 'P1 research' not in text and 'G2 replay diagnostic' not in text
    assert 'G2 diagnostic' not in text, 'the stage line must not keep the runner label'
    assert 'baseline_lane0_frozen' in text and '3' in text and 'observation only' in text
    assert before == after, 'the dashboard is an observer and must not write'
