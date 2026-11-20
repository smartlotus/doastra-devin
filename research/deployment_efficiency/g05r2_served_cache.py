"""G05R2 served-target cache: derive the executed lanes offline, under authorization.

The aligned arm may only ever see ``SERVED_TARGETS.npy [N, executed, 2]``. Those
rows are an exact slice of the frozen raw full-horizon cache: one window's sixteen
lanes come from a single ``conditional_sample`` under that window's registered
seed, so slicing ``1:7`` is bit-identical to re-sampling the teacher and then
applying LeRobot's served slice. The derivation therefore costs no GPU time and no
new teacher noise, and it is receipt-bound to the source hashes it came from.

This is a registered phase (G05R2-A), so it still refuses to write without an
authorization bound to the aligned digest. Nothing here trains or evaluates.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

PROTOCOL_PATH = ROOT / 'reports/deployment_direction_20261004/G05R2_PROTOCOL.json'


def main(argv=None):
    from research.deployment_efficiency import execution
    from research.deployment_efficiency import g05_protocol as protocol_mod
    from research.deployment_efficiency import g05_teacher_cache as cache_mod

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default=str(PROTOCOL_PATH))
    parser.add_argument('--cache', default=None,
                        help='the frozen raw cache to derive from; defaults to the '
                             'protocol-registered source cache')
    parser.add_argument('--run', default=None,
                        help='run directory holding authorization.json')
    parser.add_argument('--max-windows', type=int, default=None,
                        help='derive a truncated cache for inspection; the receipt marks '
                             'it incomplete so training refuses it')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)

    protocol = protocol_mod.load_protocol(args.protocol)
    digest = protocol_mod.protocol_digest(protocol)
    block = protocol.get('served_cache') or {}
    if not block:
        raise SystemExit('this protocol does not register a served-target cache')
    source = Path(args.cache) if args.cache else ROOT / block['source_cache']
    out = cache_mod.served_cache_root(digest)
    run = Path(args.run) if args.run else out

    if args.dry_run:
        source_cache = cache_mod.read_historical_cache(source)
        print(json.dumps({
            'protocol_id': protocol['protocol_id'], 'digest': digest,
            'source_cache': str(source), 'out': str(out),
            'source_shape': list(source_cache['targets'].shape),
            'planned_served_shape': [len(source_cache['manifest']['window_ids']),
                                     int(block['executed_chunk_length']), 2],
            'slice_rule': block['slice_rule'], 'writes': False}, indent=2,
            ensure_ascii=False))
        return 0

    authorization = run / 'authorization.json'
    if not authorization.is_file():
        print(f'REFUSED: no authorization at {authorization}\n'
              f'This entry never mints one. It needs a structured authorization bound to '
              f'protocol digest {digest} with authorized_actions including '
              f"'derive-served-target-cache'.", file=sys.stderr)
        return 6
    auth = json.loads(authorization.read_text(encoding='utf-8-sig'))
    execution.check_authorization(auth, action='derive-served-target-cache',
                                  protocol_digest=digest, run_root=run)

    source_cache = cache_mod.read_historical_cache(source)
    if args.max_windows is not None:
        inspect_root = out.parent / f'{out.name}__inspect'
        written = cache_mod.write_served_cache(source, protocol, digest,
                                              out_root=inspect_root,
                                              limit=int(args.max_windows))
        print(json.dumps({'inspection_only': True, 'out': str(inspect_root),
                          'source_shape': list(source_cache['targets'].shape),
                          'served_shape': written['manifest']['served_shape'],
                          'note': 'a truncated cache is incomplete by construction; the '
                                  'aligned arm refuses it',
                          'receipt': written['receipt']}, indent=2, ensure_ascii=False))
        return 0

    written = cache_mod.write_served_cache(source, protocol, digest)
    report = {
        'schema': 'g05r2-served-cache-report-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'protocol_id': protocol['protocol_id'], 'protocol_digest': digest,
        'out': str(out.relative_to(ROOT).as_posix()),
        'source_cache': str(source.relative_to(ROOT).as_posix()),
        'window_pool_from_cache': True,
        'receipt': written['receipt'],
        'note': 'derived offline from the frozen raw cache; the same per-window seed, so '
                'no teacher re-sampling was needed',
    }
    (out / 'SERVED_CACHE_REPORT.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
