"""One-time, explicit migration for the user's 2026-09-26 repair and +30h request.

Does not launch, clear STOP, change scientific configuration or edit old receipts.
The amendment names both runtime versions; historical probe validation stays historical.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import n9_spatial_eval as n9
from spatial.core import file_hash, read_json, write_json, inside
from spatial.control import process_alive, safe_json


def apply(run, evidence):
    run = inside(ROOT, run)
    frozen = read_json(run / 'frozen_protocol.json')
    state = read_json(run / 'state.json')
    if any(process_alive(p) for p in [state.get('coordinator')] + state.get('children', [])):
        raise ValueError('pause the actual run before operational migration')
    if process_alive(safe_json(ROOT / '.runtime/campaign.lock')):
        raise ValueError('a live project owner prevents migration')
    evidence = inside(ROOT, evidence)
    receipt = read_json(evidence)
    if receipt.get('verdict') != 'PASS':
        raise ValueError('repair test evidence is not PASS')
    sources = n9.n9_source_manifest()['runtime']
    original = frozen['source_manifest']['runtime']
    changed = sorted(k for k in set(sources) | set(original) if sources.get(k) != original.get(k))
    allowed = {'scripts/n9_spatial_eval.py', 'scripts/n9_operations.py',
               'scripts/n9_recovery_check.py', 'scripts/n9_resume_support.py'}
    if not set(changed) <= allowed:
        raise ValueError(f'unreviewed runtime changes: {set(changed) - allowed}')
    config = frozen['config']
    recovery = read_json(inside(ROOT, config['acceptance_evidence']['recovery']['receipt']))
    row = {'schema': 'n9-operational-amendment-v1', 'created': n9.now(),
           'authorization': 'User 2026-09-26: repair N9 pause/resume/CPU coexistence/startup and add 30 active hours; use BAT controls only.',
           'original_freeze_sha256': file_hash(run / 'frozen_protocol.json'),
           'original_runtime': original, 'approved_runtime': sources, 'changed_paths': changed,
           'historical_recovery_runtime': recovery['runtime_sources'],
           'original_cap_hours': config['budget']['total_active_hours_cap'], 'added_hours': 30,
           'new_cap_hours': config['budget']['total_active_hours_cap'] + 30,
           'used_seconds_at_migration': state['used_seconds'],
           'test_evidence': str(evidence.relative_to(ROOT)), 'test_evidence_sha256': file_hash(evidence),
           'scientific_config_modified': False, 'historical_evidence_modified': False,
           'historical_probe_scope': 'Verified as evidence of the original runtime only; new operational behavior is covered by the linked repair checks.',
           'cache_contract': 'size/mtime_ns/ctime_ns/inode and exact file membership; changed inputs rehashed; N9_FULL_VERIFY=1 bypasses cache'}
    target = run / 'operational_amendment_20260926.json'
    write_json(target, row)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--evidence', required=True)
    args = parser.parse_args()
    print(apply(args.run, args.evidence))
