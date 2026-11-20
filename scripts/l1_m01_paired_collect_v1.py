"""Collect the paired PushT cohort S3 needs, and measure the cost while doing it.

Two jobs per base reset seed, deliberately at the SAME seed: a home episode and one whole-frame
joint translation of it.  Disjoint seeds across conditions would produce rows, not pairs - the
machine holds zero same-seed pairs today, which is exactly why M00 refuses to admit a consistency
pilot on the existing pools.

Collection is authorized by its own scope marker (acquisition, not training): the pilot's config
digest is not yet stable because it is frozen only after this material exists, so binding a
collection ticket to a pre-freeze digest would be binding it to a value that changes every call.

The measured seconds per accepted attempt are written out as a cost receipt, because the M01 budget
refuses to certify while `paired_expert_attempt_seconds` is an assumption.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _key, _value in {'HF_HOME': '.runtime/cache/hf', 'HF_HUB_CACHE': '.runtime/cache/hf/hub',
                     'HF_DATASETS_CACHE': '.runtime/cache/datasets',
                     'TORCH_HOME': '.runtime/cache/torch',
                     'TORCH_EXTENSIONS_DIR': '.runtime/torch_extensions',
                     'XDG_CACHE_HOME': '.runtime/cache', 'TEMP': '.runtime/tmp',
                     'TMP': '.runtime/tmp', 'TMPDIR': '.runtime/tmp',
                     'MPLCONFIGDIR': '.runtime/matplotlib', 'CUDA_CACHE_PATH': '.runtime/cuda',
                     'NUMBA_CACHE_DIR': '.runtime/numba', 'HF_HUB_OFFLINE': '1',
                     'HF_DATASETS_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                     'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1',
                     'PYTHONUTF8': '1'}.items():
    os.environ[_key] = _value if _value in ('1', ':4096:8') else str(ROOT / _value)

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import m01_method_pilot_v1 as protocol  # noqa: E402
from research.generalization import m01_paired_collect_v1 as builder  # noqa: E402

MIN_FREE_BYTES = 16_000_000_000
COLLECTION_SCHEMA = 'l1-m01-paired-collection-v1'
#: families 0-29 become train (60 rows over a declared 32), 30-39 become validation (20 rows over a
#: declared 10).  Both partitions carry margin, because an expert shortfall must not be repaired by
#: moving a held-out family into train.
TRAIN_FAMILIES = 30


def now_utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def machine_gate():
    """The collector renders the simulator, so it takes the GPU: refuse rather than collide."""
    reasons = []
    if (ROOT / 'STOP').exists():
        reasons.append('project-root STOP present')
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                              '--format=csv,noheader'], capture_output=True, text=True, timeout=30)
        rows = [row for row in (out.stdout or '').splitlines() if row.strip()]
        if out.returncode != 0:
            reasons.append(f'nvidia-smi failed rc={out.returncode}')
        elif rows:
            reasons.append('GPU busy: ' + '; '.join(rows[:4]))
    except Exception as exc:                                     # noqa: BLE001
        reasons.append(f'GPU state unreadable: {exc}')
    free_bytes = shutil.disk_usage(ROOT).free
    if free_bytes < MIN_FREE_BYTES:
        reasons.append(f'only {free_bytes / 1024 ** 3:.1f} GiB free, gate needs 16 GiB')
    return {'dispatchable': not reasons, 'reasons': reasons, 'free_bytes': free_bytes}


def collection_jobs(*, base_seeds, shifted_kinds):
    """Two attempts per family, sharing one base reset seed.

    The shared seed is the whole point: a home row and a shifted row drawn from different seeds are
    not two descriptions of one state, and a consistency term over them would be measuring nothing.
    """
    from spatial.core import conditions
    if len(set(int(seed) for seed in base_seeds)) != len(base_seeds):
        raise ValueError('a base reset seed may appear only once: two home attempts at one seed '
                         'would create two rows that the pair table cannot tell apart')
    lookup = {row['id']: row for row in conditions()}
    problems = builder.cohort_plan_problems(shifted_kinds=shifted_kinds,
                                            base_reset_families=len(base_seeds))
    if problems:
        raise ValueError('; '.join(problems))
    jobs = []
    for index, seed in enumerate(base_seeds):
        kind = shifted_kinds[index % len(shifted_kinds)]
        # the whole family goes to one split: a home row in train and its partner in validation
        # would be a leak through the pair table, which is exactly what tau calibration consumes
        split = 'train' if index < TRAIN_FAMILIES else 'validation'
        for name in ('home', kind):
            row = dict(lookup[name])
            if name != 'home' and row.get('kind') in (None, 'home'):
                row['kind'] = name.split('_')[0]
            jobs.append({'condition': row, 'seed': int(seed), 'split': split})
    paired = {}
    for job in jobs:
        paired.setdefault(job['seed'], set()).add(job['condition']['id'])
    if not all(len(states) == 2 for states in paired.values()):
        raise ValueError('every base reset seed must carry both a home and a shifted attempt')
    return jobs


def authorize(path):
    """A collection ticket is refused unless it names this protocol and grants collection."""
    ticket = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    problems = []
    if ticket.get('protocol') != protocol.PROTOCOL:
        problems.append(f'ticket is bound to {ticket.get("protocol")!r}, not {protocol.PROTOCOL}')
    if ticket.get('execution_enabled') is not True:
        problems.append('ticket does not enable execution')
    if not ticket.get('authorized_by_user'):
        problems.append('ticket carries no authorized_by_user')
    if 'collect_paired_cohort' not in (ticket.get('authorized_actions') or []):
        problems.append('ticket does not grant collect_paired_cohort')
    return {'granted': not problems, 'problems': problems,
            'cap_hours': ticket.get('cap_hours'), 'path': str(path)}


def collect(run, jobs, c, *, hours_limit_seconds, progress=None):
    """Run the registered expert collector over the paired job list."""
    from spatial.expert_data import collect as spatial_collect
    started = time.monotonic()
    rows = spatial_collect(run, jobs, c, hours=max(0.5, hours_limit_seconds / 3600.0),
                          minimum_train_per_cell=1)
    elapsed = time.monotonic() - started
    return rows, elapsed


def cost_receipt(*, rows, elapsed_seconds, families):
    accepted = len(rows or [])
    receipt = {
        'schema': 'l1-m01-paired-cost-receipt-v1', 'written_utc': now_utc(),
        'attempts_accepted': accepted, 'wall_seconds': round(elapsed_seconds, 3),
        'seconds_per_accepted_attempt': (round(elapsed_seconds / accepted, 5) if accepted else None),
        'families': families,
        'rule': ('wall seconds over accepted attempts; the M01 budget reads this file instead of '
                 'reusing another cohort\'s expert timing'),
        'note': 'a shortfall in accepted attempts is reported, never filled by reusing other seeds'}
    if not accepted:
        receipt['note'] += ' (nothing accepted: the cost stays unmeasured, not zero)'
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true', help='print the paired schedule, CPU only')
    parser.add_argument('--collect', action='store_true')
    parser.add_argument('--authorization', default=None)
    parser.add_argument('--run', default=None)
    parser.add_argument('--build-table', action='store_true',
                        help='build the pair table from an existing collection run')
    args = parser.parse_args(argv)
    if args.plan:
        plan = builder.pair_plan(base_seeds=list(range(protocol.COHORT_SEED_WINDOW[0],
                                                      protocol.COHORT_SEED_WINDOW[0]
                                                      + protocol.COLLECTION_CELL_MIX[
                                                          'base_reset_families'])),
                                 shifted_kinds=protocol.COLLECTION_CELL_MIX['shifted_kinds'])
        jobs = collection_jobs(base_seeds=[item['base_reset_seed'] for item in plan['jobs']],
                               shifted_kinds=protocol.COLLECTION_CELL_MIX['shifted_kinds'])
        print(json.dumps({'protocol': protocol.PROTOCOL, 'families': plan['families'],
                          'attempts': len(jobs), 'seed_window': protocol.COHORT_SEED_WINDOW,
                          'first_jobs': jobs[:4]}, indent=2, default=str))
        return 0
    if args.collect:
        if not args.authorization:
            print(json.dumps({'status': 'BLOCKED', 'reason': 'no --authorization ticket'}))
            return 6
        ticket = authorize(args.authorization)
        if not ticket['granted']:
            print(json.dumps({'status': 'BLOCKED', 'problems': ticket['problems']}))
            return 6
        gate = machine_gate()
        if not gate['dispatchable']:
            print(json.dumps({'status': 'BLOCKED_MACHINE', 'reasons': gate['reasons']}))
            return 7
        from spatial.expert_data import collection_config
        from spatial.core import write_json
        c = collection_config()
        run = Path(args.run) if args.run else ROOT / protocol.COHORT_ROOT_TEMPLATE
        plan = builder.pair_plan(base_seeds=list(range(
            protocol.COHORT_SEED_WINDOW[0],
            protocol.COHORT_SEED_WINDOW[0] + protocol.COLLECTION_CELL_MIX['base_reset_families'])),
            shifted_kinds=protocol.COLLECTION_CELL_MIX['shifted_kinds'])
        jobs = collection_jobs(base_seeds=[item['base_reset_seed'] for item in plan['jobs']],
                               shifted_kinds=protocol.COLLECTION_CELL_MIX['shifted_kinds'])
        rows, elapsed = collect(run, jobs, c, hours_limit_seconds=3600 * float(
            ticket['cap_hours'] or 1.0), progress=None)
        write_json(run / 'paired_collection_receipt.json',
                   cost_receipt(rows=rows, elapsed_seconds=elapsed, families=plan['families']))
        table = builder.build_pair_table(
            [{**row, 'cell': row['cell'] if 'cell' in row else row['condition']['id']}
             for row in rows], _conditions())
        out = ROOT / protocol.PAIR_TABLE_PATH
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json(out, table)
        print(json.dumps({'status': 'COLLECTED', 'run': str(run), 'accepted': len(rows),
                          'pairs': len(table['pairs']), 'support': table['support'],
                          'tau_preview': builder.tau_preview(table),
                          'pair_table': str(out)}, indent=2, default=str))
        return 0
    if args.build_table:
        run = Path(args.run if args.run else ROOT / protocol.COHORT_ROOT_TEMPLATE)
        dataset = json.loads((run / 'dataset.json').read_text(encoding='utf-8-sig'))
        rows = [{'id': row['id'], 'seed': row['seed'],
                 'cell': row['cell'] if 'cell' in row else row['condition']['id'],
                 'path': row['path']} for row in dataset['episodes']]
        table = builder.build_pair_table(rows, _conditions())
        out = ROOT / protocol.PAIR_TABLE_PATH
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(table, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        print(json.dumps({'accepted_rows': len(rows), 'pairs': len(table['pairs']),
                          'support': table['support'], 'tau_preview': builder.tau_preview(table),
                          'certify': builder.certify_table(
                              table, minimum_base_families=24, minimum_pairs=24,
                              minimum_family_pairs=1),
                          'written': str(out)}, indent=2, default=str))
        return 0
    parser.print_help()
    return 2


def _conditions():
    from spatial.core import conditions
    return conditions()


if __name__ == '__main__':
    raise SystemExit(main())
