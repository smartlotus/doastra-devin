"""Freeze reset recipes from audited registries; no simulation episodes execute."""
import importlib.util
import json
from pathlib import Path

import numpy as np

from manipulation_lab.storage import digest, file_hash, read_json

LAB = Path(__file__).resolve().parents[1]
DEST = LAB / 'configs/cubeplace_memory_20261009/INITIAL_STATES.json'


def main():
    if DEST.exists():
        value = read_json(DEST)
        if digest(value['payload']) != value['sha256']:
            raise ValueError('Frozen initial-state checksum mismatch')
        print(f'Existing freeze retained: {DEST}')
        return
    module_spec = importlib.util.spec_from_file_location('historical_registry_reader', LAB / 'scripts/run_c_base_competence_v2_20261001.py')
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    registry = module.harvest_registry()
    if registry['files_skipped_over_size'] or registry['files_unreadable']:
        raise ValueError('Registry coverage incomplete; cannot declare new initial states')
    used = set(int(s) for s in registry['seeds'])
    start = 910000
    while any(s in used for s in range(start, start + 60)):
        start += 100
    bundle_path = LAB / 'datasets/c_base_v2_pool_20261001/bundle.json'
    bundle = read_json(bundle_path)['payload']
    train = sorted((r for r in bundle['episodes'] if r['id'] in bundle['splits']['train']), key=lambda r: r['id'])
    cp1 = []
    for index in np.linspace(0, len(train) - 1, 4, dtype=int):
        row = train[index]
        manifest = read_json(Path(row['source_run']) / 'manifest.json')
        if file_hash(Path(row['source_run']) / 'manifest.json') != row['source_manifest_sha256']:
            raise ValueError('Original training source changed')
        if manifest['identity'].get('reset_profile', 'default') != 'default':
            raise ValueError('CP1 needs an explicitly implemented reset profile')
        cp1.append({key: row[key] for key in ('id', 'seed', 'source_run', 'source_index', 'source_manifest_sha256', 'trace_sha256')})
    states = []
    for seed in range(start, start + 60):
        rng = np.random.default_rng(seed)
        states.append({'seed': seed, 'object_xy': (np.asarray([.24, 0.]) + rng.uniform(-.008, .008, 2)).tolist(),
                       'goal_xy': (np.asarray([.24, .065]) + rng.uniform(-.008, .008, 2)).tolist(),
                       'control_target': [.22, -.04, .09], 'reset_profile': 'default'})
    payload = {'schema': 'cubeplace-memory-initial-states-v1', 'bundle_file_sha256': file_hash(bundle_path),
               'environment_sha256': file_hash(LAB / 'src/manipulation_lab/env.py'),
               'task_spec': bundle['task_contract']['spec'], 'CP1': cp1, 'CP3': states[:20], 'CP4': states[20:],
               'registry_audit': {k: registry[k] for k in ('registry_names', 'files_scanned', 'files_skipped_over_size', 'files_unreadable')},
               'collision_check': '60 reset seed IDs absent from every scanned seed registry',
               'physical_state_status': 'RESET_RECIPES_FROZEN; settled simulator state must be materialized and checked at launch',
               'reset_joint_recipe': [0., -1.7, 1.7, 1.3, 0., .8], 'settling_steps': 250,
               'expert_or_student_episodes_executed': 0}
    DEST.write_text(json.dumps({'payload': payload, 'sha256': digest(payload)}, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'file': str(DEST), 'CP1': len(cp1), 'CP3': 20, 'CP4': 40, 'reset_seed_start': start, 'registries_scanned': registry['files_scanned']}))


if __name__ == '__main__':
    main()
