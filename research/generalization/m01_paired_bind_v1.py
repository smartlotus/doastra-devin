"""Bind a collected paired cohort into the artifacts S3's freeze refuses to run without.

`m01_method_pilot_v1.freeze()` deliberately refuses until three things exist on disk: a qualified
cohort bundle, a pair table whose pairing is explained row by row, and a difference review that
licenses a method claim.  This module produces the first two from real collected episodes, reusing
the sequence the S1 cohorts already proved (expert gate PASS -> pre-registered hash order selection
within each split -> train-only fitted statistics -> verify), and never invents a substitute when the
material is short: a shortfall is returned as a terminal status.

Nothing here trains, renders, collects or launches.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# this module is both an importable and a CLI entry, so it bootstraps its own path like the drivers
for _key, _value in {'HF_HOME': '.runtime/cache/hf', 'HF_HUB_CACHE': '.runtime/cache/hf/hub',
                     'HF_DATASETS_CACHE': '.runtime/cache/datasets',
                     'TORCH_HOME': '.runtime/cache/torch', 'XDG_CACHE_HOME': '.runtime/cache',
                     'TEMP': '.runtime/tmp', 'TMP': '.runtime/tmp', 'TMPDIR': '.runtime/tmp',
                     'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
                     'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'PYTHONDONTWRITEBYTECODE': '1',
                     'PYTHONNOUSERSITE': '1', 'PYTHONUTF8': '1'}.items():
    os.environ[_key] = _value if _value in ('1', ':4096:8') else str(ROOT / _value)
for _entry in (str(ROOT / 'src'), str(ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from research.generalization import m01_method_pilot_v1 as protocol  # noqa: E402
from research.generalization import m01_paired_collect_v1 as pairs  # noqa: E402

SCHEMA = "l1-m01-paired-bind-v1"


def now_utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def order_key(row):
    """The frozen selection rule: sha256(id) ascending, applied inside each partition."""
    return hashlib.sha256(str(row['id']).encode()).hexdigest()


def select_rows(episodes, *, train_rows, validation_rows, required_cells):
    """Split by the pre-registered order, then refuse if the structure it produced is wrong.

    Returns (train, validation, unused, problems).  Problems are terminal: the remedy is a new
    cohort version, never re-picking episodes after seeing which cells survived.
    """
    train_pool = sorted([r for r in episodes if r['split'] == 'train'], key=order_key)
    validation_pool = sorted([r for r in episodes if r['split'] == 'validation'], key=order_key)
    problems = []
    if len(train_pool) < train_rows:
        problems.append(f'train pool {len(train_pool)} below the declared {train_rows}')
    if len(validation_pool) < validation_rows:
        problems.append(f'validation pool {len(validation_pool)} below the declared {validation_rows}')
    train = train_pool[:train_rows]
    validation = validation_pool[:validation_rows]
    used = {r['id'] for r in train} | {r['id'] for r in validation}
    unused = sorted(r['id'] for r in episodes if r['id'] not in used)
    if {r['seed'] for r in train} & {r['seed'] for r in validation}:
        problems.append('a base reset family is shared between train and validation')
    if len({r['seed'] for r in train + validation}) != len(train) + len(validation):
        problems.append('two selected episodes share one family inside a split')
    covered = {r['cell'] for r in train} | {r['cell'] for r in validation}
    if covered != set(required_cells):
        problems.append('the frozen hash order dropped registered cells: '
                        f'missing {sorted(set(required_cells) - covered)}')
    return train, validation, unused, problems


def build_pair_table_for(run_root, selected, conditions):
    """Pair rows only where one base reset seed carries both a home and a shifted episode.

    Episodes that were collected but not selected are excluded on purpose: the pair table must
    describe the material the students will actually train on, so a pair crossing into held-out
    rows would leak the calibration.
    """
    rows = [{'id': row['id'], 'seed': row['seed'], 'cell': row['cell'], 'split': row['split'],
             'path': ROOT / row['path'] if not Path(row['path']).is_absolute() else Path(row['path'])}
            for row in selected]
    table = pairs.build_pair_table(rows, conditions)
    table['bound_utc'] = now_utc()
    table['selected_rows'] = len(rows)
    table['selection_scope'] = ('only episodes inside the frozen train/validation selection may '
                                'form pairs; collected-but-unused rows are excluded so tau cannot '
                                'be calibrated on held-out material')
    return table


def bind(cohort=None, *, run_root=None, write=True):
    cohort = cohort or protocol.COHORT
    run_root = Path(run_root) if run_root else ROOT / protocol.COHORT_ROOT_TEMPLATE
    result = {'schema': SCHEMA, 'cohort': cohort, 'run_root': str(run_root), 'status': None,
              'problems': []}
    dataset_path = run_root / 'dataset.json'
    if not dataset_path.is_file():
        result['status'] = 'NO_DATASET'
        result['problems'].append(f'no collected cohort at {dataset_path}')
        return result
    gate = read_json(run_root / 'gate.json') if (run_root / 'gate.json').is_file() else {}
    if gate.get('verdict') != 'PASS':
        result['status'] = 'TECHNICALLY_INADMISSIBLE'
        result['problems'].append(f'expert gate verdict {gate.get("verdict")!r}, not PASS')
        return result
    terminal = read_json(run_root / 'terminal.json') if (run_root / 'terminal.json').is_file() else {}
    if terminal.get('dataset_sha256') != sha256(dataset_path):
        result['status'] = 'TECHNICALLY_INADMISSIBLE'
        result['problems'].append('expert manifest drift: terminal.json does not hash dataset.json')
        return result
    dataset = read_json(dataset_path)
    episodes = dataset['episodes']
    train, validation, unused, problems = select_rows(
        episodes, train_rows=protocol.TRAIN_PER_COHORT,
        validation_rows=protocol.VALIDATION_PER_COHORT, required_cells=protocol.COHORT_CELLS)
    if problems:
        result['status'] = protocol.METHOD_NOT_ADMITTED
        result['problems'] = problems
        result['support'] = {'train': len(train), 'validation': len(validation),
                             'unused': len(unused)}
        return result
    from spatial.student_data import prepare_bundle
    from research.generalization.scoped_stats import build_scoped_bundle, verify_scoped_bundle
    from spatial.core import conditions

    out_dir = run_root / 'bundles'
    out_dir.mkdir(exist_ok=True)
    made = prepare_bundle(out_dir / 'v1', dataset_path)
    v1_path = Path(made) if isinstance(made, (str, Path)) and made else out_dir / 'v1' / 'bundle.json'
    train_ids = [row['id'] for row in train]
    scoped_path = out_dir / 'bundle_paired.json'
    made_scoped = build_scoped_bundle(v1_path, train_ids, scoped_path, overwrite=True)
    if isinstance(made_scoped, (str, Path)) and made_scoped:
        scoped_path = Path(made_scoped)
    verify_scoped_bundle(scoped_path)
    table = build_pair_table_for(run_root, train + validation, conditions())
    table_path = ROOT / protocol.PAIR_TABLE_PATH
    material = None
    receipt = read_json(run_root / 'paired_collection_receipt.json') \
        if (run_root / 'paired_collection_receipt.json').is_file() else None
    if write:
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table_path.write_text(json.dumps(table, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        material = protocol.pair_material_state(bundle=str(scoped_path.relative_to(ROOT)),
                                                pair_table=str(table_path.relative_to(ROOT)))
    else:
        # a dry run judges the in-memory table through the consumer's own rules, writing nothing
        from research.generalization import deploy_consistency_v1 as method
        tau = method.calibrate_tau(table, floor=protocol.TAU_FLOOR_M)
        floors = {key: value for key, value in protocol.PAIR_FLOORS.items() if key != 'source'}
        material = {'tau': tau,
                    'material': method.pair_material_report(table, tau=tau['tau_m'], **floors)}
        material['verdict'] = ('SUFFICIENT' if material['material']['verdict'] == 'SUFFICIENT'
                               else protocol.METHOD_NOT_ADMITTED)
        material['failures'] = list(material['material']['failures'])
    result.update({
        'status': 'BOUND' if write else 'DRY_RUN',
        'bundle': str(scoped_path.relative_to(ROOT)), 'bundle_sha256': sha256(scoped_path),
        'v1_bundle': str(v1_path.relative_to(ROOT)),
        'pair_table': str(table_path.relative_to(ROOT)),
        'pair_table_sha256': sha256(table_path) if table_path.is_file() else None,
        'train_ids': sorted(train_ids),
        'validation_ids': sorted(row['id'] for row in validation),
        'collected_but_unused': unused,
        'pair_support': table['support'], 'tau': (material or {}).get('tau'),
        'material_verdict': (material or {}).get('verdict'),
        'material_failures': (material or {}).get('failures'),
        'collection_cost_receipt': receipt,
        'note': 'freeze still requires the difference review to license a method claim; binding '
                'material neither grants nor assumes it'})
    if write:
        payload = {k: v for k, v in result.items() if k != 'train_ids'}
        (run_root / 'M01_BIND_RECEIPT.json').write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + '\n', encoding='utf-8')
    return result


def bind_into_config(cfg, bound):
    """Attach the bound artifacts to a config so `freeze` can accept it."""
    if bound.get('status') not in ('BOUND', 'DRY_RUN'):
        raise ValueError(f'refusing to bind an unbound cohort: {bound.get("status")} '
                         + ';'.join(bound.get('problems') or []))
    cfg = json.loads(json.dumps(cfg))
    cfg['data'] = dict(cfg.get('data') or {})
    cfg['data']['bundle_abs'] = bound['bundle']
    cfg['data']['bundle_sha256'] = bound['bundle_sha256']
    cfg['data']['pair_table_path'] = bound['pair_table']
    cfg['data']['pair_table_sha256'] = bound['pair_table_sha256']
    cfg['data']['cohort_bound'] = {'cohort': bound['cohort'], 'bound_utc': now_utc(),
                                   'train_rows': len(bound['train_ids']),
                                   'validation_rows': len(bound['validation_ids']),
                                   'collected_but_unused': bound['collected_but_unused'],
                                   'collection_cost_receipt': bound.get('collection_cost_receipt')}
    cfg['data'].pop('cohort_to_be_collected', None)
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='compute without writing anything')
    parser.add_argument('--run-root', default=None)
    args = parser.parse_args(argv)
    bound = bind(run_root=args.run_root, write=not args.dry_run)
    print(json.dumps({k: v for k, v in bound.items() if k != 'train_ids'}, indent=2, default=str))
    return 0 if bound['status'] in ('BOUND', 'DRY_RUN') else 3


if __name__ == '__main__':
    raise SystemExit(main())
