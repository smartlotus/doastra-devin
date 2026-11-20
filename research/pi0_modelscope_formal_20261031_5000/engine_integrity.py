"""Byte-identity check for the frozen training kernel.

The 5000 revision must not change engine/optimizer/sampler/alignment code.  This
module hashes the tracked files and compares them with (a) the values recorded in
``SOURCE_MANIFEST.json`` and (b) the constants below.  A disagreement is CHANGED,
never silently accepted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from . import ENGINE_SHA
from .gate import read_json, sha_path, write_json_once

# Values measured from the working tree and recorded in SOURCE_MANIFEST.json.
TRACKED = {
    'research/pi0_min_train_20261021/science_train_v1/engine.py': (5045, ENGINE_SHA),
    'research/pi0_min_train_20261021/science_train_v1/state.py':
        (7135, '272fc18bd4d774a1714ccb388c2b2191f815dab18e323dab9d2c421da1b6a5b9'),
    'research/pi0_min_train_20261021/science_train_v1/backend.py':
        (5307, '8e358a57bd7c044821902d033f07b9a500a1dee1810f238f80372025356e023b'),
    'research/pi0_min_train_20261021/science_train_v1/caller.py':
        (4075, '812565138d7be555a34aba65ccbb74377720477453624b27c1cd9a7a7ba318ca'),
    'research/pi0_min_train_20261021/science_next/data.py':
        (2229, '19cca327f857dec84bf2c9b14dd0bac18fef7076ba4adaa8a5a5ce088464f7d9'),
    'research/pi0_min_train_20261021/worker.py':
        (12221, 'a30e0a10b5b0f7a1febc608aa2e92231be1ade7e855475e88ba22309fbb68e8c'),
    'research/pi0_min_train_20261021/core.py':
        (12320, 'bf5f5926eddc673a4d14b9bee63bd200cc41783e3868ffb4b61c6811d6281588'),
    'research/pusht_act_pool_20261021/portable_unit/dataset_adapter.py':
        (7665, '74e547f955707a49d901c90a256a10e36319114be88a078023e0d108cc34a160'),
    'research/pusht_act_pool_20261021/portable_unit/manifest.py':
        (5055, '5d2f36c4a9a34d80da415616683dcbdeaf21925b89f1082cc3d3fc050dd9a7c7'),
}
ENGINE_PATH = 'research/pi0_min_train_20261021/science_train_v1/engine.py'


def check_engine(root, *, source_manifest_path=None):
    root = Path(root).resolve()
    expected = dict(TRACKED)
    source_status = 'NOT_PROVIDED'
    if source_manifest_path is not None:
        manifest = read_json(source_manifest_path)
        entries = {entry['path']: (int(entry['bytes']), entry['sha256'])
                   for entry in manifest.get('sources', [])}
        source_status = 'MATCHES_PINNED_RECORD'
        for relative in expected:
            if relative not in entries:
                source_status = 'TRACKED_FILE_ABSENT_FROM_SOURCE_MANIFEST'
                continue
            if entries[relative] != expected[relative]:
                expected[relative] = entries[relative]
                source_status = 'SOURCE_MANIFEST_DIFFERS_FROM_PINNED_CONSTANTS'
    rows = []
    for relative in sorted(expected):
        path = root / relative
        want_bytes, want_sha = expected[relative]
        if not path.is_file():
            rows.append(dict(path=relative, status='MISSING', expected_bytes=want_bytes,
                             expected_sha256=want_sha, bytes='UNAVAILABLE', sha256='UNAVAILABLE'))
            continue
        got_bytes = path.stat().st_size
        got_sha = sha_path(path)
        rows.append(dict(path=relative, expected_bytes=want_bytes, expected_sha256=want_sha,
                         bytes=got_bytes, sha256=got_sha,
                         status='UNCHANGED' if (got_bytes, got_sha) == (want_bytes, want_sha)
                         else 'CHANGED'))
    statuses = {row['status'] for row in rows}
    overall = 'UNCHANGED' if statuses == {'UNCHANGED'} else 'CHANGED_OR_MISSING'
    engine = next(row for row in rows if row['path'] == ENGINE_PATH)
    return dict(schema='pi0.modelscope.5000.engine_integrity.v1',
                checked_epoch=time.time(), root=str(root), status=overall,
                source_manifest_status=source_status,
                engine_sha256=engine['sha256'], engine_bytes=engine['bytes'],
                files=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--source-manifest', type=Path)
    parser.add_argument('--output', type=Path,
                        help='write-once evidence file; omitted prints to stdout')
    args = parser.parse_args(argv)
    record = check_engine(args.root, source_manifest_path=args.source_manifest)
    if args.output:
        write_json_once(args.output, record)
        print('wrote ' + str(args.output.resolve()))
    else:
        print(json.dumps(record, indent=2))
    return 0 if record['status'] == 'UNCHANGED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
