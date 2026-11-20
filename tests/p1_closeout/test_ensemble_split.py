"""F3 CPU tests: the ensemble arm must really aggregate predictions, and every gate must be able to go red."""
from types import SimpleNamespace
import numpy as np
import pytest
from research.ensemble_split import config, worker
from research.skill_recovery import rollout
from research.p1_closeout.contract import digest


class Backend:
    STOP = 14

    def __init__(self):
        self.env = self; self.ee = 2; self.max_steps = 1000; self.tick = 0
        self.device = SimpleNamespace(type='cpu')
        self.torch = SimpleNamespace(manual_seed=lambda _: None,
                                     cuda=SimpleNamespace(is_available=lambda: False,
                                                          manual_seed_all=lambda _: None))
        self.model = SimpleNamespace(body=lambda _: SimpleNamespace(id=1))

    def reset(self, condition, seed):
        self.tick = 0; return self.obs()

    def obs(self):
        image = np.clip(np.arange(192, dtype='uint8').reshape(8, 8, 3) + self.tick * 5, 0, 255)
        return {'tick': self.tick, 'cam_top': image, 'cam_side': image.copy()}

    def step(self, action):
        self.tick += 1
        return self.obs(), 0.0, self.tick == self.STOP, False, {}

    def truth(self, obs):
        done = obs['tick'] == self.STOP
        return {'dxy': 0.01 if done else 0.1, 'yaw_error_deg': 0.0 if done else 8.0,
                'block_yaw': 0.0 if done else 0.14, 'target_yaw': 0.0, 'block_xy': np.zeros(2),
                'target_xy': np.ones(2) * 0.1, 'ee_xy': np.zeros(2), 'joint_state': np.zeros(5)}


class Server:
    """Chunk lanes and ticks both vary, so a single lane is distinguishable from an average."""

    def __init__(self):
        self.seen = []

    def synchronize(self):
        pass

    def chunk(self, window):
        tick = int(window[-1]['tick']); self.seen.append(tick)
        return np.stack([np.array([0.1 * tick + 0.05 * lane, 0.02 - 0.03 * lane]) for lane in range(6)])


@pytest.fixture(autouse=True)
def no_contacts():
    original = rollout._contact_flags
    rollout._contact_flags = lambda *args: []
    yield
    rollout._contact_flags = original


def run(mode):
    backend, server = Backend(), Server()
    row, arrays = rollout.trajectory(backend, server, condition={'id': 'home'}, reset_seed=7,
                                     inference_seed=7, mode=mode, horizon=6, max_steps=1000)
    return row, arrays, server


def test_every_arm_uses_its_registered_mode_and_a_distinct_query_schedule():
    assert config.MODES == {'baseline_h6': 'h6', 'baseline_h1': 'h1', 'baseline_te': 'h1_te'}
    h6_row, _h6, h6_server = run('h6')
    te_row, te, te_server = run('h1_te')
    assert h6_row['generations'] == 3 and h6_server.seen == [0, 6, 12], 'h6 holds one window for six actions'
    assert te_row['generations'] == te_row['steps'] == 14, 'te must re-condition every step'
    assert te_server.seen == list(range(14))


def test_ensemble_executes_an_average_over_covering_predictions_not_the_head_lane():
    te_row, te, _server = run('h1_te')
    steps = np.asarray(te['captured_replan_steps']) if 'captured_replan_steps' in te else None
    # Rebuild the predictions the ensemble could see, then bound the executed action by their convex hull.
    ticks = list(range(te_row['steps']))
    predictions = {}
    for start in range(0, te_row['steps'], 1):
        tick = ticks[start]
        for lane in range(6):
            predictions.setdefault(start + lane, []).append(
                np.array([0.1 * tick + 0.05 * lane, 0.02 - 0.03 * lane]))
    executed = np.asarray(te['action_xy'])
    head_only = np.array([[0.1 * tick, 0.02] for tick in ticks])
    departures = np.linalg.norm(executed - head_only, axis=1)
    assert departures.max() > 1e-6, 'an ensemble that only executed lane 0 would be the h1 arm again'
    for index in range(te_row['steps']):
        covering = [p for start, plist in predictions.items() if start == index for p in plist]
        low = np.min(np.asarray(covering), axis=0); high = np.max(np.asarray(covering), axis=0)
        assert np.all(executed[index] >= low - 1e-9) and np.all(executed[index] <= high + 1e-9), \
            'the ensemble action must stay inside the range of the predictions covering that step'


def test_lane_accounting_is_exact_for_the_lane_arms_and_exempted_for_the_ensemble():
    from research import lane_provenance as lp
    for mode, arm in (('h6', 'baseline_h6'), ('h1', 'baseline_h1')):
        backend, server = Backend(), Server()
        callback, capture = lp.instrument(None, horizon=6, action_dim=2)
        row, arrays = rollout.trajectory(backend, server, condition={'id': 'home'}, reset_seed=7,
                                         inference_seed=7, mode=mode, horizon=6, max_steps=1000,
                                         on_replan=callback)
        report = capture.compare_to_executed(np.asarray(arrays['action_xy'], dtype=np.float64))
        assert report['matches'] is True, arm + ' must reconcile lane for lane'
    backend, server = Backend(), Server()
    callback, capture = lp.instrument(None, horizon=6, action_dim=2)
    row, arrays = rollout.trajectory(backend, server, condition={'id': 'home'}, reset_seed=7,
                                     inference_seed=7, mode='h1_te', horizon=6, max_steps=1000,
                                     on_replan=callback)
    assert capture.compare_to_executed(np.asarray(arrays['action_xy'], dtype=np.float64))['matches'] is False


def pool(base=config.BASE, count=config.STATES):
    return {'base_seed': base, 'resets': [{'seed': base + k, 'initial_state_sha256': 'h%d' % k}
                                          for k in range(count)]}


def test_effective_cfg_refuses_a_wrong_pool_and_launch_freezes_the_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'RUN', tmp_path)
    cfg = {'digest': 'root', 'diagnostic': {'train_seeds': [6101, 6102], 'arms': list(config.ARMS),
                                            'states': config.STATES, 'reset_payload': pool(20274001)}}
    with pytest.raises(ValueError, match='F3 reset identity mismatch'):
        config.effective_cfg(cfg, pool(config.BASE, 20))
    bound = config.effective_cfg(cfg, pool())
    assert bound['diagnostic']['registered_initial_hashes']['%d' % config.BASE] == 'h0'
    assert cfg['diagnostic']['reset_payload']['base_seed'] == 20274001, 'the parity-check pool must stay'
    common_write = tmp_path / 'PIPELINE_STATE.json'
    common_write.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='cannot change a launched F3 run'):
        config.prepare()


def row_for(seed, arm, reset, success, *, lane_ok=None):
    reconciled = arm != 'baseline_te' if lane_ok is None else lane_ok
    return {'reset_seed': reset, 'valid': True, 'success': success, 'mode': config.MODES[arm],
            'stage': 'complete' if success else 'rotation_completion', 'generations': 3, 'wall_s': 1.0,
            'steps': 6, 'contract_digest': seed, 'arm': arm, 'train_seed': 6101,
            'lane_accounting_segments': 3,
            'lane_accounting_max_abs_error': 0.0 if reconciled else 0.25,
            'initial_state_sha256': 'h%d' % (reset - config.BASE), 'lane_accounting_matches': reconciled}


def write_units(run, cfg, arm, rows, *, chunks=True):
    from research.skill_recovery import common
    for row in rows:
        arrays = {'action_xy': np.zeros((row['steps'], 2), dtype=np.float64)}
        if chunks:
            arrays['captured_predicted_chunks'] = np.tile(np.arange(12, dtype=np.float64).reshape(6, 2),
                                                          (row['generations'], 1, 1))
            arrays['captured_replan_steps'] = np.arange(row['generations'], dtype=np.int64) * 6
        row['contract_digest'] = cfg['digest']
        common.episode_unit(run, 'diagnostic', "%d|%s|%d" % (row['train_seed'], arm, row['reset_seed']),
                            row=row, arrays=arrays)


def populated(tmp_path, name, cfg, rows_by_arm, *, chunks_for=lambda arm: True, lane_ok=True):
    run = tmp_path / name
    for arm, rows in rows_by_arm.items():
        if not lane_ok and arm != 'baseline_te':
            rows = [dict(row, lane_accounting_matches=False) for row in rows]
        write_units(run, cfg, arm, rows, chunks=chunks_for(arm))
    return run, {('6101|%s' % arm): rows for arm, rows in rows_by_arm.items()}


def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'RUN', tmp_path)
    base = {'digest': 'f3-fixture'}
    base['diagnostic'] = {'train_seeds': [6101], 'arms': list(config.ARMS), 'states': config.STATES,
                          'registered_initial_hashes': {str(config.BASE + k): 'h%d' % k
                                                       for k in range(config.STATES)}}
    base['digest'] = digest(base)
    full = {arm: [row_for(6101, arm, config.BASE + k, k < 3) for k in range(config.STATES)]
            for arm in config.ARMS}
    return base, {('6101|%s' % arm): rows for arm, rows in full.items()}, full


def keyed(full):
    return {('6101|%s' % arm): rows for arm, rows in full.items()}


def test_finish_refuses_incomplete_lanes_unreconciled_arms_and_missing_chunks(tmp_path, monkeypatch):
    cfg, rows, full = fixture(tmp_path, monkeypatch)
    run, stored = populated(tmp_path, 'complete', cfg, full)
    assert worker.finish(cfg, run, stored)['models']['6101']['summary']['baseline_h6']['successes'] == 3
    short = {key: (list(value)[:20] if key.endswith(config.ARMS[0]) else value)
             for key, value in stored.items()}
    with pytest.raises(ValueError, match='F3 arm incomplete'):
        worker.finish(cfg, run, short)
    skewed = {key: [dict(r) for r in value] for key, value in stored.items()}
    skewed['6101|baseline_te'][0]['reset_seed'] = config.BASE + config.STATES + 5
    with pytest.raises(ValueError, match='raw receipt mismatch'):
        worker.finish(cfg, run, skewed)
    lane_bad = {arm: [dict(r, lane_accounting_matches=False) for r in value] if arm != 'baseline_te'
                else value for arm, value in full.items()}
    run2, stored2 = populated(tmp_path, 'lane-bad', cfg, lane_bad)
    with pytest.raises(ValueError, match='lane accounting not reconciled'):
        worker.finish(cfg, run2, stored2)
    no_chunk = {arm: value for arm, value in full.items()}
    run3, stored3 = populated(tmp_path, 'no-chunk', cfg, no_chunk, chunks_for=lambda arm: arm != 'baseline_h1')
    with pytest.raises(ValueError, match='chunk provenance missing'):
        worker.finish(cfg, run3, stored3)


def test_decide_applies_the_four_registered_readings():
    gate = {'ensembling_recovers': 'r1', 'ensembling_partial': 'r2', 'tail_carries_nothing': 'r3',
            'unresolved': 'r4'}

    def model(primary, secondary):
        return {'ensembling_vs_plan_following_te_minus_h6': {'difference_pp': primary},
                'ensembling_vs_head_only_te_minus_h1': {'difference_pp': secondary}}
    assert worker.decide({'6101': model(-2, 18), '6102': model(3, 12)}, gate)['reading'] == 'ensembling_recovers'
    assert worker.decide({'6101': model(-20, 15), '6102': model(-16, 22)}, gate)['reading'] == 'ensembling_partial'
    assert worker.decide({'6101': model(-40, 2), '6102': model(-35, -1)}, gate)['reading'] == 'tail_carries_nothing'
    assert worker.decide({'6101': model(-8, 6), '6102': model(-9, 20)}, gate)['reading'] == 'unresolved'
    assert worker.decide({'6101': model(-2, 18), '6102': model(3, 12)}, gate)['automatic_additional_budget'] is False


def stub_model(primary, secondary):
    return {'ensembling_vs_plan_following_te_minus_h6': {'difference_pp': primary},
            'ensembling_vs_head_only_te_minus_h1': {'difference_pp': secondary}}


def test_the_launched_contract_archives_ensemble_as_a_list_so_only_the_accessor_reads_it():
    ensemble = config.load()['ensemble']
    assert not isinstance(ensemble, dict), ('the launched F3 contract holds a single-element list; if this '
                                           'ever flips to a dict, revisit every parent reader')
    gate = config.decision_gate(config.load())
    assert set(gate) == {'ensembling_recovers', 'ensembling_partial', 'tail_carries_nothing', 'unresolved'}
    assert 'both fixed models' in gate['ensembling_recovers']


def test_decide_runs_on_the_gate_the_parent_actually_reads():
    gate = config.decision_gate(config.load())
    result = worker.decide({'6101': stub_model(-2, 18), '6102': stub_model(3, 12)}, gate)
    assert result['reading'] == 'ensembling_recovers'
    assert result['rule'] == gate['ensembling_recovers']


def test_te_minus_h1_field_carries_candidate_minus_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'RUN', tmp_path)
    base = {'digest': 'f3-fixture'}
    base['diagnostic'] = {'train_seeds': [6101], 'arms': list(config.ARMS), 'states': config.STATES,
                          'registered_initial_hashes': {str(config.BASE + k): 'h%d' % k
                                                        for k in range(config.STATES)}}
    base['digest'] = digest(base)
    full = {'baseline_h6': [row_for(6101, 'baseline_h6', config.BASE + k, False) for k in range(config.STATES)],
            'baseline_h1': [row_for(6101, 'baseline_h1', config.BASE + k, False) for k in range(config.STATES)],
            'baseline_te': [row_for(6101, 'baseline_te', config.BASE + k, True) for k in range(config.STATES)]}
    run, stored = populated(tmp_path, 'signed', base, full)
    field = worker.finish(base, run, stored)['models']['6101']['ensembling_vs_head_only_te_minus_h1']
    assert field['difference_pp'] == 100.0, 'te minus h1 must be positive when only te succeeds'
    assert field['candidate_only_wins'] == config.STATES and field['reference_only_wins'] == 0
