"""CPU checks of draw semantics, paired statistics and exact-run continuation."""
import copy
from types import SimpleNamespace
import numpy as np
import pytest
from research.g2_diagnostic import analysis, runner, control, config
from research.skill_recovery import common, cycle_control


SPEC = {'noise_streams': {'a': 91001, 'b': 91002}, 'rms_mm': 2.}


class Server:
    def chunk(self, window): return np.zeros((6, 2), dtype='float32')
    def synchronize(self): pass
    def close(self): pass


class Backend:
    def __init__(self, *args):
        self.env = SimpleNamespace(model=SimpleNamespace(body=lambda _: SimpleNamespace(id=1)))
        self.ee = 2; self.contact = False
    def truth(self, _): return {'dxy': .1}
    def close(self): pass


def test_antithetic_draws_match_counter_and_amplitude(monkeypatch):
    monkeypatch.setattr(runner.rollout, '_contact_flags', lambda b, *_: [b.contact])
    backend = Backend()
    a = runner.Probe(Server(), backend, 'noise_a', SPEC, 77)
    anti = runner.Probe(Server(), backend, 'anti_a', SPEC, 77)
    b = runner.Probe(Server(), backend, 'noise_b', SPEC, 77)
    for _ in range(4):
        positive = a.chunk([{}]); negative = anti.chunk([{}]); other = b.chunk([{}])
        assert np.array_equal(positive, -negative)
        assert not np.array_equal(positive, other)
        assert np.sqrt(np.square(positive).sum(-1).mean()) == pytest.approx(.002)
        assert np.count_nonzero(positive[:, 1]) == 0
    backend.contact = True
    assert np.count_nonzero(a.chunk([{}])) == 0
    backend.contact = False
    assert np.count_nonzero(a.chunk([{}])) == 0
    # Draw counter remains aligned across exposure histories.
    anti.chunk([{}]); anti.chunk([{}])
    assert np.array_equal(a.events[-1]['proposed'], -anti.events[-1]['proposed'])


def test_baseline_never_applies_and_resume_recreates_same_draws(monkeypatch):
    monkeypatch.setattr(runner.rollout, '_contact_flags', lambda *_: [False])
    base = runner.Probe(Server(), Backend(), 'baseline_before', SPEC, 77)
    assert np.count_nonzero(base.chunk([{}])) == 0
    a = runner.Probe(Server(), Backend(), 'noise_a', SPEC, 77)
    np.random.seed(1); first = a.chunk([{}])
    np.random.seed(900); replay = runner.Probe(Server(), Backend(), 'noise_a', SPEC, 77).chunk([{}])
    assert np.array_equal(first, replay)


def test_clustered_interval_does_not_count_four_draws_as_eighty_resets():
    rows = lambda wins: [{'reset_seed': k, 'success': k < wins} for k in range(20)]
    result = runner.clustered_effect([rows(0), rows(0)], [rows(10)] * 4)
    assert result['reset_clusters'] == 20
    assert result['difference_pp'] == 50
    assert result['reset_cluster_bootstrap_95_pp'] == [30., 70.]
    with pytest.raises(ValueError, match='pairing'): runner.clustered_effect([rows(0)], [rows(10)[:-1]])


def test_reservation_duplicate_resume_and_budget_retention(tmp_path, monkeypatch):
    monkeypatch.setattr(control, 'launcher_alive', lambda _: False)
    cfg = {'digest': 'fixed'}; run = tmp_path / 'diagnostic'
    control.start(cfg, run, 'launch', 'fixture')
    with pytest.raises(FileExistsError): control.start(cfg, run, 'launch', 'duplicate')
    common.write_json(run / 'budget_ledger.json', {'spent_seconds': 19., 'cap_seconds': 7200.})
    cycle_control.request_pause(run, note='CPU fixture')
    control.start(cfg, run, 'resume', 'fixture resume')
    assert common.read_json(run / 'budget_ledger.json')['spent_seconds'] == 19.
    assert not (run / 'STOP').exists()
    common.write_json(run / 'BUDGET_EXHAUSTED.json', {'spent_seconds': 7201.})
    with pytest.raises(ValueError, match='exhausted'): control.start(cfg, run, 'resume', 'fixture resume')
    assert common.read_json(run / 'budget_ledger.json')['spent_seconds'] == 19.
    with pytest.raises(ValueError, match='cannot create'): control.start(cfg, tmp_path / 'missing', 'resume', 'fixture')


def test_completed_and_live_runs_are_retained(tmp_path, monkeypatch):
    cfg = {'digest': 'fixed'}
    common.write_json(tmp_path / 'PIPELINE_STATE.json', {'status': 'COMPLETE', 'contract_digest': 'fixed'})
    with pytest.raises(ValueError, match='completed'): control.start(cfg, tmp_path, 'resume', 'fixture')
    monkeypatch.setattr(control, 'dispatch_alive', lambda _: True)
    with pytest.raises(ValueError, match='still alive'): control.start(cfg, tmp_path, 'launch', 'fixture')


def test_saved_receipt_corruption_is_not_silently_replayed(tmp_path):
    common.episode_unit(tmp_path, 'diagnostic', 'one', row={'contract_digest': 'fixed'}, arrays={'a': np.zeros(1)})
    assert runner.verified_unit(tmp_path, 'one', {'digest': 'fixed'})
    with pytest.raises(ValueError, match='identity'): runner.verified_unit(tmp_path, 'one', {'digest': 'changed'})
    next((tmp_path / 'units/diagnostic').glob('*.npz')).write_bytes(b'broken')
    with pytest.raises(ValueError, match='drift'): runner.verified_unit(tmp_path, 'one', {'digest': 'fixed'})


def test_cpu_pause_mid_episode_replays_only_uncommitted_unit(tmp_path, monkeypatch):
    """Actual runner, budget/STOP and atomic receipts; fake backend never invokes GPU."""
    monkeypatch.setattr(runner.rollout, '_contact_flags', lambda *_: [False])
    cfg = {'digest': 'fixture', 'runtime_sources': {'isolated': 'fixed'}, 'diagnostic': {
        **SPEC, 'cap_hours': 1., 'train_seeds': [6101], 'arms': list(config.ARMS), 'states': 2, 'episodes': 12,
        'reset_payload': {'resets': [{'seed': k, 'initial_state_sha256': str(k)} for k in (1, 2)]},
        'registered_initial_hashes': {'1': '1', '2': '2'}}}
    pause_run = tmp_path / 'pause'; pause_run.mkdir()
    continuous = tmp_path / 'continuous'; continuous.mkdir()
    calls = []; interrupt = [True]
    def trajectory(backend, probe, *, reset_seed, on_replan, **kwargs):
        calls.append((probe.arm, reset_seed))
        chunks = []
        for step in (0, 6):
            chunks.append(probe.chunk([{}]))
            if probe.arm == 'baseline_before' and reset_seed == 2 and step == 6 and interrupt[0]:
                cycle_control.request_pause(pause_run, note='isolated incomplete unit')
            on_replan({'step': step})
        arrays = {'action_xy': np.concatenate(chunks), 'block_xy': np.zeros((13, 2))}
        return {'steps': 12, 'valid': True, 'success': True, 'stage': 'complete', 'reset_seed': reset_seed}, arrays
    monkeypatch.setattr(runner.rollout, 'trajectory', trajectory)
    with common.worker_session(pause_run, stage='isolated CPU pause'):
        assert runner.execute(cfg, pause_run, backend_factory=Backend, server_factory=lambda *_: Server()) is None
    receipts = list((pause_run / 'units/diagnostic').glob('*.json'))
    assert len(receipts) == 1
    first_hash = common.sha256_file(receipts[0])
    old_spent = common.read_json(pause_run / 'budget_ledger.json')['spent_seconds']
    cycle_control.resume(pause_run, note='fixture')
    interrupt[0] = False; calls.clear()
    with common.worker_session(pause_run, stage='isolated CPU resume'):
        result = runner.execute(cfg, pause_run, backend_factory=Backend, server_factory=lambda *_: Server())
    assert result['total_episodes'] == 12 and len(calls) == 11
    assert common.sha256_file(receipts[0]) == first_hash
    assert common.read_json(pause_run / 'budget_ledger.json')['spent_seconds'] >= old_spent
    with common.worker_session(continuous, stage='isolated CPU baseline'):
        runner.execute(cfg, continuous, backend_factory=Backend, server_factory=lambda *_: Server())
    for receipt in (continuous / 'units/diagnostic').glob('*.json'):
        key = common.read_json(receipt)['key']
        a = common.episode_unit(continuous, 'diagnostic', key)
        b = common.episode_unit(pause_run, 'diagnostic', key)
        assert a[0] == b[0]
        assert all(np.array_equal(value, b[1][name]) for name, value in a[1].items())
    # Full reentry skips every committed unit and never instantiates a model/backend.
    no_load = lambda *_: (_ for _ in ()).throw(AssertionError('completed work loaded a model'))
    with common.worker_session(pause_run, stage='isolated CPU reentry'):
        runner.execute(cfg, pause_run, backend_factory=no_load, server_factory=no_load)


def test_analysis_rejects_inconsistent_success_predicate():
    row = {'steps': 1, 'success': True}
    arrays = {'action_xy': np.zeros((1, 2)), 'dxy': np.ones(2), 'yaw_error_deg': np.zeros(2)}
    with pytest.raises(ValueError, match='success receipt'): analysis.metrics(row, arrays)


def test_resource_wait_pause_releases_owner_and_resumes_immediately(tmp_path, monkeypatch):
    monkeypatch.setattr(control, 'launcher_alive', lambda _: False)
    cfg = {'digest': 'fixed'}
    control.start(cfg, tmp_path, 'launch', 'fixture')
    monkeypatch.setattr(config, 'validate', lambda *_: None)
    def wait(run):
        cycle_control.request_pause(run, note='isolated admission pause')
        common.write_json(run / 'PAUSE_REQUEST.json', {'boundary': 'resource admission'})
        from research.p1_closeout.runtime import Paused
        raise Paused('fixture')
    monkeypatch.setattr(control, 'wait_for_lab', wait)
    control.run_worker(cfg, tmp_path, 'fixture')
    assert control.status(tmp_path)['status'] == 'PAUSED'
    assert not common.owner_alive(tmp_path)
    assert common.read_json(tmp_path / 'heartbeat.json')['status'] == 'PAUSED'
    control.start(cfg, tmp_path, 'resume', 'fixture')
    assert not (tmp_path / 'STOP').exists()


def test_resume_cannot_race_the_pending_launcher(tmp_path):
    cfg = {'digest': 'fixed'}
    control.start(cfg, tmp_path, 'launch', 'fixture')
    assert control.status(tmp_path)['launcher_alive']
    with pytest.raises(ValueError, match='still dispatching'):
        control.start(cfg, tmp_path, 'resume', 'duplicate')


def test_control_clicks_use_single_existing_owner(tmp_path):
    with common.worker_session(tmp_path / 'control', stage='isolated first control click'):
        with pytest.raises(SystemExit, match='live owner'):
            with common.worker_session(tmp_path / 'control', stage='isolated second control click'):
                raise AssertionError('duplicate click obtained ownership')


def test_pause_before_admission_is_paused_not_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'validate', lambda *_: None)
    monkeypatch.setattr(control, 'launcher_alive', lambda _: False)
    cfg = {'digest': 'fixed'}
    control.start(cfg, tmp_path, 'launch', 'fixture')
    cycle_control.request_pause(tmp_path, note='isolated immediate pause')
    control.run_worker(cfg, tmp_path, 'fixture')
    assert control.status(tmp_path)['status'] == 'PAUSED'
    assert common.read_json(tmp_path / 'heartbeat.json')['status'] == 'PAUSED'
    assert not common.owner_alive(tmp_path)
    control.start(cfg, tmp_path, 'resume', 'fixture')
