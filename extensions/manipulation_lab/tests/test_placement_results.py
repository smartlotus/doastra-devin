from pathlib import Path
import pytest
from manipulation_lab import placement_results as r, horizon_runtime as h, storage, cubeplace_behavior


def fixture_window(tmp_path, monkeypatch, missing=False):
    p = h.load_plan(h.PLACEMENT_PLAN_PATH)
    monkeypatch.setattr(r, 'inside', lambda v: Path(v) if Path(v).is_absolute() else tmp_path / v)
    monkeypatch.setattr(storage, 'inside', lambda v: Path(v))
    monkeypatch.setattr(r, 'verify_initial_trace', lambda *a: None)
    monkeypatch.setattr(r, 'eval_report', lambda v: {'complete': True})
    seeds = [x['seed'] for x in p['initial_states']]
    expert_rows = []
    for u in p['units']:
        run = tmp_path / u['run']
        ident = {'spec': p['task_spec'], 'files': {'src/manipulation_lab/env.py': p['environment_sha256']},
                 'initial_recipes_sha256': storage.digest(p['initial_states'])}
        if u['kind'] == 'evaluation':
            m = next(x for x in p['models'] if f"{x['arm']}_{x['seed']}" == u['model'])
            ident.update(execution_action_steps=4, checkpoint_training_action_steps=4, checkpoint_sha256=m['checkpoint_sha256'],
                checkpoint_receipt_sha256=m['checkpoint_receipt_sha256'], checkpoint_path=str(tmp_path / m['checkpoint']),
                train_step=10000, placement_feedback=u['feedback'], max_seconds=u['active_cap_seconds'],
                disk_floor_bytes=p['disk_floor_bytes'], conditions=[{'id': 'home', 'kind': 'home', 'delta': [0., 0.]}])
        rows = []
        for i, recipe in enumerate(p['initial_states']):
            state = {'fixture_state': i}
            success = u['kind'] == 'expert' or i < {'baseline': 2, 'hold': 3, 'align': 6}[u['feedback']['mode']]
            row = {'index': i, 'seed': recipe['seed'], 'success': success, 'termination': 'technical_failure' if missing and u['id'] == 'B_886101_align' and i == 9 else 'success' if success else 'timeout',
                'initial_state': {'state': state, 'settled_state_sha256': storage.digest(state), 'recipe_sha256': storage.digest(recipe)},
                'feedback_overrides': 0 if u['kind'] == 'expert' or u['feedback']['mode'] == 'baseline' else 3,
                'steps': 10, 'clipped_actions': 1, 'trace_sha256': 'fixture', 'inference': {'chunk_queries': 3, 'select_action_seconds': .1}}
            storage.write_json(run / 'episodes' / f'{i:03d}' / 'episode.json', row); rows.append(row)
        manifest = {'identity': ident, 'seeds': seeds}
        if u['kind'] == 'evaluation':
            manifest['jobs'] = [{'index': i, 'seed': s, 'condition': ident['conditions'][0]} for i, s in enumerate(seeds)]
        else:
            expert_rows = rows
        storage.write_json(run / 'manifest.json', manifest)
    monkeypatch.setattr(r, 'report', lambda v: {'complete': 10, 'episodes': expert_rows})
    return p


def test_three_contrasts_do_not_confuse_original_A_B_with_statistics_labels(tmp_path, monkeypatch):
    p = fixture_window(tmp_path, monkeypatch)
    result = r.analyze(p)
    assert result['development_signal'] and result['complete']
    assert result['comparisons']['B_align_vs_baseline']['equal_seed_mean_difference_pp'] == 40
    assert result['comparisons']['B_align_vs_hold']['equal_seed_mean_difference_pp'] == 30
    assert result['comparisons']['B_hold_vs_baseline']['equal_seed_mean_difference_pp'] == 10
    assert not result['automatic_additional_budget']


def test_missing_outcome_never_becomes_policy_failure(tmp_path, monkeypatch):
    p = fixture_window(tmp_path, monkeypatch, missing=True)
    result = r.analyze(p)
    assert not result['complete'] and not result['development_signal']
    assert result['rates']['B_886101_align']['eligible'] == 9
    assert result['comparisons']['B_align_vs_baseline']['per_seed']['886101']['paired_n'] == 9


def test_result_export_atomic_idempotent_and_provenance_clear(tmp_path, monkeypatch):
    p = fixture_window(tmp_path, monkeypatch)
    result = r.analyze(p)
    def behavior(run):
        episodes = []
        for i in range(10):
            record = storage.read_json(run / 'episodes' / f'{i:03d}' / 'episode.json')
            episodes.append({'index': i, 'seed': record['seed'], 'trace_path': str(run / 'episodes' / f'{i:03d}' / 'trace.npz'),
                'trace_sha256': 'fixture', 'effective_lift': True, 'released_after_lift': True, 'complete_success': record['success'], 'release_distances_mm': [15 if record['success'] else 25]})
        return {'eligible': 10, 'episodes': episodes, 'stage_counts': {key: (sum(e['complete_success'] for e in episodes) if key == 'complete_success' else 10)
                for key in ('recorded_double_contact', 'effective_lift', 'near_goal_after_lift', 'released_after_lift', 'complete_success')}}
    monkeypatch.setattr(cubeplace_behavior, 'aggregate_run', behavior)
    output = tmp_path / 'results'
    receipt = r.write_results(output, p, result)
    assert r.write_results(output, p, result) == receipt
    assert len((output / 'EPISODES.csv').read_text().splitlines()) == 121
    assert 'not students that learned' in (output / 'REPORT.md').read_text()
    (output / 'REPORT.md').write_text('corrupt')
    with pytest.raises(ValueError):
        r.write_results(output, p, result)
