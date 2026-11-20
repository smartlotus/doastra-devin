import pytest
from manipulation_lab.cubeplace_unit import execute_unit


def test_cp1_routes_to_existing_worker_without_running_simulation(monkeypatch):
    from manipulation_lab import cubeplace_cp1
    calls = []
    def worker(run, freeze, **options):
        calls.append((run, freeze, options))
        return {'fixture': True}
    monkeypatch.setattr(cubeplace_cp1, 'run_cp1', worker)
    assert execute_unit('CP1', resume=True) == {'fixture': True}
    assert calls[0][2] == {'resume': True, 'max_seconds': 600}


def test_unknown_unit_and_confirmation_cannot_execute():
    with pytest.raises(ValueError, match='Unknown registered'):
        execute_unit('other')
    with pytest.raises(ValueError, match='separately bound'):
        execute_unit('CP4_expert', stage='confirmation')


def test_mismatched_actual_initial_tensors_block_evaluation(tmp_path, monkeypatch):
    import json
    from dataclasses import asdict
    from pathlib import Path
    from manipulation_lab import cubeplace_unit, learning, storage
    monkeypatch.setattr(cubeplace_unit, 'ROOT', tmp_path)
    monkeypatch.setattr(cubeplace_unit, 'CONFIG_ROOT', tmp_path / 'configs')
    monkeypatch.setattr(storage, 'inside', lambda p: Path(p))
    (tmp_path / 'configs').mkdir()
    dataset = tmp_path / 'dataset'
    dataset.mkdir()
    (dataset / 'bundle.json').write_text('{}')
    jobs, states = [], {}
    for arm, mode in [('A', 'zero_v1'), ('B', 'executed_target_v1')]:
        name = f'{arm}_886101'
        run = tmp_path / name
        run.mkdir()
        recipe = asdict(learning.TrainSpec(seed=886101, updates=10000, purpose='research',
                                         task_reference='goal_position_v1', control_memory=mode))
        config = tmp_path / 'configs' / f'{name}.json'
        config.write_text(json.dumps(recipe))
        identity = {'training': recipe, 'dataset_sha256': storage.file_hash(dataset / 'bundle.json')}
        key = storage.digest(identity)
        (run / 'manifest.json').write_text(json.dumps({'identity': identity, 'identity_hash': key}))
        jobs.append({'seed': 886101, 'arm': arm, 'run': name, 'config': f'configs/{name}.json'})
        states[str(run / 'checkpoints/step_010000')] = {'step': 10000, 'train_spec': recipe, 'identity': key,
                                                     'dataset': str(dataset), 'initial_digest': arm * 64}
    (tmp_path / 'configs/PREPARATION.json').write_text(json.dumps({'dataset': str(dataset), 'jobs': jobs}))
    monkeypatch.setattr(learning, 'load_checkpoint', lambda p: states[str(p)])
    with pytest.raises(ValueError, match='identical initial tensors'):
        cubeplace_unit.verify_final_models()
