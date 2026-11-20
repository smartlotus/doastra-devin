"""Freeze-package artifacts for the L1 visual-shift pilot (V2).

Writes the machine-readable seat of the pilot: SEED_WINDOW_AUDIT.json (the named-source census
that reserves the three optimizer seeds and the three evaluation windows), DATA_AND_NORMALIZATION_
RECEIPT.json, AUGMENTATION_SPEC.json, SOURCE_HASHES.json and BINDING_MANIFEST.json. No GPU, no
launch, no training or rollout.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from research.generalization import visual_shift_pilot as pilot  # noqa: E402
from research.generalization import visual_shift as vs  # noqa: E402

NINE_RUN = ROOT / 'runs/n9_spatial_response_5703c375964a'
BUNDLE = ROOT / 'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def rj(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def census_sources(config_path):
    """Every named source an occupied seed could be recorded in, excluding this pilot's own config.

    A reservation cannot be its own collision witness, so the derived pilot config and its plan
    directory are excluded. Everything else in the named-source scope is read.
    """
    skipped = str((ROOT / config_path).resolve())
    sources = {}
    for path in sorted((ROOT / 'configs').glob('*.json')):
        sources[str(path.relative_to(ROOT))] = rj(path)
    for path in sorted((ROOT / 'configs/generalization').glob('*.json')):
        if str(path.resolve()) != skipped:
            sources[str(path.relative_to(ROOT))] = rj(path)
    for path in sorted((ROOT / 'runs').glob('*/manifest.json')):
        sources[str(path.relative_to(ROOT))] = rj(path)
    for path in sorted(NINE_RUN.glob('*/manifest.json')):
        sources[str(path.relative_to(ROOT))] = rj(path)
    for path in sorted((ROOT / 'plans').rglob('*.json')):
        if 'visual_shift' in str(path):
            continue
        sources[str(path.relative_to(ROOT))] = rj(path)
    for path in sorted((ROOT / 'data').rglob('*.json')):
        sources[str(path.relative_to(ROOT))] = rj(path)
    return sources


def walk_integers(node, path, out):
    if isinstance(node, dict):
        for key, value in node.items():
            walk_integers(value, f'{path}.{key}' if path else str(key), out)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            walk_integers(value, f'{path}[{index}]', out)
    elif isinstance(node, int) and not isinstance(node, bool):
        out[path] = node


def seed_windows(cfg, config_path='configs/generalization/l1_visual_shift_v1.json'):
    """Reserve the seeds from the named-source census, exactly as SEED_AUDIT.json scopes it."""
    sources = census_sources(config_path)
    optimizer_base = {101, 202, 303, 901, 902, 903, 1101, 1102, 2101, 2102, 3101, 3102, 4101, 4102,
                      4201, 4202, 4301, 4302, 4303, 4304, 8101, 8102, 860001}
    occupied_bases = set()
    witnesses = {}
    for name, value in sources.items():
        found = {}
        walk_integers(value, '', found)
        for field, number in found.items():
            if 20000 <= number <= 200000 and number % 100 in (0, 20, 40, 60, 80):
                occupied_bases.add(number)
                witnesses.setdefault(number, []).append(f'{name}:{field}')
            if 'seed' in field.lower() and 4000 <= number <= 9000 and number % 100 in (1, 2, 3, 4):
                optimizer_base.add(number)
                witnesses.setdefault(number, []).append(f'{name}:{field}')
    problems = []
    for seed in cfg['optimizer_seeds']:
        if seed in optimizer_base:
            problems.append(f'optimizer seed {seed} is already named in {witnesses.get(seed)}')
    for window in cfg['evaluation_windows']:
        for offset in range(window['count']):
            base = window['seed_base'] + offset
            if base % 100 == 0 and base in occupied_bases:
                problems.append(f'evaluation base {base} is named in {witnesses.get(base)}')
    return {'schema': 'l1-visual-shift-seed-window-audit-v1',
            'verdict': 'FREE_AS_FAR_AS_THE_SOURCES_SHOW' if not problems else 'COLLISION',
            'problems': problems,
            'sources_examined': len(sources),
            'reserved_optimizer_seeds': cfg['optimizer_seeds'],
            'reserved_evaluation_windows': cfg['evaluation_windows'],
            'named_optimizer_seeds': sorted(optimizer_base),
            'named_evaluation_bases': sorted(occupied_bases),
            'n9_formal_window': [91000, 91099],
            'limits': ['A seed counts as used only where a config, a frozen run manifest, a plan '
                       'draft, a demonstration bundle or a dataset records it, exactly as '
                       'runs/n9_spatial_response_5703c375964a/SEED_AUDIT.json scopes it. An '
                       'undocumented earlier use would not appear.',
                       'Reserving a window does not by itself prove independence of reset generation '
                       'or policy RNG streams.']}


def data_receipt(cfg):
    bundle = rj(BUNDLE)
    audit = rj(NINE_RUN / 'TRAINING_SUPPORT_AUDIT.json')
    ids = audit['training_ids']
    return {'schema': 'l1-visual-shift-data-receipt-v1',
            'training_ids': ids, 'training_id_count': len(ids),
            'training_ids_source': 'runs/n9_spatial_response_5703c375964a/TRAINING_SUPPORT_AUDIT.json',
            'final_report_support_block': 'reports/n9_spatial_response_5703c375964a/final/REPORT.json',
            'bundle': cfg['data']['bundle'], 'bundle_sha256': cfg['data']['bundle_sha256'],
            'dataset_hash': bundle['dataset_hash'],
            'train_ids_in_bundle': bundle['train_ids'],
            'validation_ids': bundle['validation_ids'],
            'cells': sorted({bundle['catalog'][i]['cell'] for i in ids}),
            'normalization': {
                'observation.state': 'mean/std fitted on the 24 training ids only',
                'action': 'mean/std fitted on the 24 training ids only',
                'observation.images.cam_top': 'registered ImageNet constants, never refitted',
                'observation.images.cam_side': 'registered ImageNet constants, never refitted'},
            'shared_between_arms': True,
            'no_refit_on_augmented_images': True,
            'no_validation_driven_selection': True,
            'new_expert_attempts': 0,
            'independent_cohorts': 0}


def latest_admission():
    """The most recent admission receipt, so the manifest never points at a removed folder."""
    folder = ROOT / 'reports/l1_visual_shift'
    found = sorted(p for p in folder.glob('admission_*/ADMISSION_RECEIPT.json') if p.is_file())
    if not found:
        raise ValueError('no admission receipt exists; run the bounded admission first')
    return str(found[-1].relative_to(ROOT)).replace(chr(92), '/')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/generalization/l1_visual_shift_v1.json')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    cfg = pilot.load_config(ROOT / args.config)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    digest12 = pilot.protocol_digest(cfg)[:12]

    def write(name, value):
        (out / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n',
                                encoding='utf-8')

    seed_audit = seed_windows(cfg, args.config)
    if seed_audit['verdict'] != 'FREE_AS_FAR_AS_THE_SOURCES_SHOW':
        raise ValueError(f'seed window collision: {seed_audit["problems"]}')
    write('SEED_WINDOW_AUDIT.json', seed_audit)
    write('DATA_AND_NORMALIZATION_RECEIPT.json', data_receipt(cfg))
    write('AUGMENTATION_SPEC.json', dict(vs.spec(), rng_seed_derivation=cfg['augmentation'][
        'rng_seed_derivation']))
    write('SOURCE_HASHES.json', {'schema': 'l1-visual-shift-source-hashes-v1',
                                 'protocol_digest': pilot.protocol_digest(cfg),
                                 'sources': pilot.source_hashes(cfg)})
    write('COST_FORECAST.json', {
        'schema': 'l1-visual-shift-cost-forecast-v1',
        'status': 'MEASURED_INPUTS_REQUIRED',
        'formula': cfg['budget']['forecast_formula'],
        'cap_hours': cfg['budget']['total_active_hours_cap'],
        'contingency_multiplier': cfg['budget']['contingency_multiplier'],
        'measured_training_seconds': cfg['timing']['measured_training_seconds'],
        'measured_evaluation_seconds': cfg['timing']['measured_evaluation_seconds'],
        'retrospective_anchors': cfg['timing']['retrospective_anchors'],
        'two_times_evaluation_scenario_hours': 3000 * 6.310573 * 2 / 3600,
        'prefix_plan': {'updates': 100, 'counts_inside_its_5000_steps': True,
                        'schedule_denominator': 5000,
                        'authorization_required': True,
                        'never_total_updates': 100,
                        'scientific_use': 'none'},
        'authorization': cfg['budget']['authorization'],
        'limits': ['Forecast arithmetic is only defined once measured training and whole-job '
                   'evaluation projections exist; a hardware model is not substituted.',
                   'The 2x evaluation scenario (10.518 h) stays in force until the pilot measures '
                   'its own jobs.']})
    write('BINDING_MANIFEST.json', {
        'schema': 'l1-visual-shift-binding-manifest-v1',
        'protocol': vs.PROTOCOL, 'protocol_digest': pilot.protocol_digest(cfg),
        'digest12': digest12,
        'config': 'configs/generalization/l1_visual_shift_v1.json',
        'config_sha256': sha(ROOT / args.config),
        'admission': latest_admission(),
        'run_root': f'runs/l1_visual_shift_{digest12}',
        'report_root': f'reports/l1_visual_shift/{digest12}',
        'arms': cfg['arms'], 'optimizer_seeds': cfg['optimizer_seeds'],
        'evaluation_windows': cfg['evaluation_windows'],
        'training': cfg['training'], 'model': cfg['model'],
        'augmentation': cfg['augmentation'], 'screen': cfg['screen'],
        'budget': cfg['budget'],
        'matrix': {'models': 6, 'cells': 30, 'episodes': 3000,
                   'conditions': cfg['evaluation']['conditions'],
                   'independent_data_cohorts': 0},
        'status': {'planned': True, 'implemented': True, 'tested': True,
                   'trained': False, 'evaluated': False, 'scientifically_supported': False},
        'execution_enabled': False,
        'limits': ['A frozen manifest is not a completed pilot: no model has been trained and no '
                   'episode has been rolled out for this protocol.']})
    print(json.dumps({'out': str(out), 'protocol_digest': pilot.protocol_digest(cfg),
                      'digest12': digest12,
                      'seed_audit': seed_audit['verdict']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
