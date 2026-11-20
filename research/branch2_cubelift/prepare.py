"""Prepare a bounded B2 candidate; --freeze is used only after web/local disposition."""
import argparse
import json
from pathlib import Path

import numpy as np

from .common import ROOT, LAB, RUN, REPORT, read, write, digest, sha


def candidate():
    p02 = read(LAB / '.runtime/control/operations/20261010_140459_placement_4e85dc1b/request.json')['plan']
    models = [m for m in p02['models'] if m['arm'] == 'B']
    assert sorted(m['seed'] for m in models) == [886101, 886102]
    # Metadata only: never open old dataset image/action/test arrays.
    registries = sorted((LAB / 'runs').rglob('manifest.json'))
    registries += sorted((LAB / '.runtime/control/operations').glob('*/request.json'))
    bundle = LAB / 'datasets/c_base_v2_pool_20261001/bundle.json'
    registries += [bundle]
    seen = set()
    geometry = set()

    def walk(value):
        if isinstance(value, dict):
            if isinstance(value.get('seed'), int): seen.add(value['seed'])
            for key in ('seeds', 'reset_seeds'):
                if isinstance(value.get(key), list): seen.update(x for x in value[key] if isinstance(x, int))
            if 'object_xy' in value and 'goal_xy' in value:
                geometry.add(digest({'object_xy': value['object_xy'], 'goal_xy': value['goal_xy']}))
            for v in value.values(): walk(v)
        elif isinstance(value, list):
            for v in value: walk(v)

    hashes = {}
    for path in registries:
        walk(read(path))
        hashes[path.relative_to(ROOT).as_posix()] = sha(path)
    roots = list(range(918200, 918208))
    assert not set(roots) & seen, 'Proposed roots were exposed; do not silently substitute roots'
    recipes = []
    for seed in roots:
        rng = np.random.default_rng(seed)
        recipe = {'seed': seed, 'reset_profile': 'default', 'object_xy': (np.array([.24, 0.]) + rng.uniform(-.008, .008, 2)).tolist(),
                  'goal_xy': (np.array([.24, .065]) + rng.uniform(-.008, .008, 2)).tolist(), 'control_target': [.22, -.04, .09]}
        assert digest({k: recipe[k] for k in ('object_xy', 'goal_xy')}) not in geometry
        recipes.append(recipe)
    units = []
    for model in sorted(models, key=lambda m: m['seed']):
        for recipe in recipes:
            units.append({'root': recipe['seed'], 'model_seed': model['seed'], 'checkpoint': model['checkpoint'],
                          'checkpoint_sha256': model['checkpoint_sha256'], 'recipe': recipe,
                          'run': f"runs/evaluation/b2_cubelift_20261019_v1_B{model['seed']}_root{recipe['seed']}"})
    sources = sorted((ROOT / 'research/branch2_cubelift').glob('*.py'))
    sources += sorted((LAB / 'src/manipulation_lab').glob('*.py'))
    sources += [ROOT / 'scripts/run.ps1', ROOT / 'scripts/fte_detach.ps1', ROOT / 'scripts/fte_detached_worker.ps1',
                ROOT / 'operations/b2_cubelift/entry.ps1']
    source_hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in sources}
    source_hashes[bundle.relative_to(ROOT).as_posix()] = sha(bundle)
    for model in models:
        for name in ('state.pt', 'checkpoint.json'):
            path = LAB / model['checkpoint'] / name
            source_hashes[path.relative_to(ROOT).as_posix()] = sha(path)
    result = {'schema': 'B2_ENDPOINT_DIAGNOSTIC_V1', 'status': 'CANDIDATE_NOT_NATIVE_QUALIFIED',
              'authority': 'USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016 and current human B2 full-plan/two-endpoint request',
              'scientific_question': 'Does the fixed-checkpoint contact/stable-lift stage split repeat on eight new development roots under the original goal/action/observation pipeline?',
              'root_use': 'DEVELOPMENT_DIAGNOSTIC; no independent-test/reliability or pretraining-unexposed claim',
              'pretraining_exposure': 'UNKNOWN; archived training initialization is random ACT/ResNet18, broad prior exposure not independently established',
              'root_registry_scope': 'All existing manipulation_lab run manifest metadata, operation request metadata, and original bundle metadata as listed; not a guarantee about unrecorded external use',
              'root_registry_hashes': hashes, 'units': units, 'source_hashes': source_hashes,
              'native_prefix_source_sha256': sha(LAB / 'runs/evaluation/cubeplace_placement_20261010_B_886102_baseline/episodes/000/trace.npz'),
              'caps': {'science': dict(controls=3840, physics=196000, renders=7712, resets=16),
                       'engineering': dict(controls=80, physics=4500, renders=164, resets=2),
                       'reentry': dict(controls=960, physics=49000, renders=1928, resets=4)},
              'cost_formula': 'science16*(250 reset+240*50 physics),16*2*(1+240) renders; engineering2*(250+40*50),2*2*(1+40); reentry4*(250+240*50),4*2*(1+240). Conservative reservations persist on failure, separate from exact trace counts.',
              'qualification_wall_seconds': 90, 'formal_wall_seconds': 14400, 'per_unit_wall_seconds': 600,
              'disk_floor_bytes': 2147483648, 'optimizer_updates': 0, 'teacher_queries': 0,
              'native_engineering_review_accepted': False,
              'numeric_two_seed_screening_gate': None,
              'decision': 'Report full per-root/per-seed diagnostic counts and prefix stages. No manufactured numerical pass gate; do not auto-train, add roots, swap seeds or reopen old P2. Return evidence to same web planner.',
              'pause': 'Stop after accepted control; committed episodes reused, uncommitted prefix replay charged to separate finite reentry budget; no mid-instruction or zero-recompute claim.'}
    result['digest'] = digest(result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--freeze', action='store_true')
    p.add_argument('--candidate-name', default='B2_RUNTIME_CANDIDATE.json')
    a = p.parse_args()
    c = candidate()
    if a.freeze:
        disposition = REPORT / 'RUNTIME_REVIEW_ACCEPTANCE.json'
        review = read(disposition)
        if review['status'] != 'ACCEPT_BOUNDED_NATIVE_QUALIFICATION_AND_CONDITIONAL_DIAGNOSTIC':
            raise RuntimeError('Scientific/local disposition is not ready')
        c.pop('digest')
        c['native_engineering_review_accepted'] = True
        c['scientific_disposition_sha256'] = sha(disposition)
        c['digest'] = digest(c)
        write(RUN / 'CONTRACT.json', c)
        write(RUN / 'ROOT_EXPOSURE_AUDIT.json', {'roots': sorted({u['root'] for u in c['units']}),
              'registry_hashes': c['root_registry_hashes'], 'status': 'NO_RECORDED_ID_OR_RECIPE_OVERLAP', 'scope': c['root_registry_scope']})
        print(json.dumps({'status': 'FROZEN_NOT_NATIVE_QUALIFIED', 'digest': c['digest'], 'run': str(RUN)}))
    else:
        if Path(a.candidate_name).name != a.candidate_name or not a.candidate_name.startswith('B2_RUNTIME_CANDIDATE'):
            raise ValueError('New candidate receipt filename required')
        write(REPORT / a.candidate_name, c)
        print(json.dumps({'status': c['status'], 'digest': c['digest'], 'registry_files': len(c['root_registry_hashes']), 'units': len(c['units'])}))


if __name__ == '__main__': main()
