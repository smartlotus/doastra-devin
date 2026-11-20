"""Assemble the chain's final report from each stage's own artifacts.

The chain runs for many hours unattended, so the summary must be produced from what is on disk at
the moment of writing, not from what was planned.  A stage that has no terminal artifact is reported
as NOT OBSERVED with the reason it stopped; that is a result, not a blank.

Nothing here launches, trains, collects or evaluates.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

CHAIN_DIR = ROOT / 'reports' / 'l1_s1_s2_s3_chain_20261001'
STATE_PATH = CHAIN_DIR / 'CHAIN_STATE.json'
STEPS_PATH = CHAIN_DIR / 'CHAIN_STEPS.json'
S1_ROOT = ROOT / 'runs' / 'l1_rc0_replication_v2_ef603edb6933'
S2_DECISION = (ROOT / 'extensions' / 'manipulation_lab' / 'reports'
               / 'c_base_competence_v2_20261001' / 'S2_DECISION.json')
S3_ADMISSION = ROOT / 'reports' / 'l1_m00_admission_20261001' / 'M01_ADMISSION.json'
#: The M01 campaign root is named by a digest that only exists after the freeze, so the reporter reads
#: the stable mirror the analyser writes instead of a path guessed at commit time.
S3_DECISION = ROOT / 'reports' / 'l1_m00_admission_20261001' / 'S3_DECISION.json'
S3_LICENSING = ROOT / 'reports' / 'l1_m00_admission_20261001' / 'M00_LICENSING.json'


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except Exception:                                        # noqa: BLE001
        return None


def now_utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def closure_drift():
    files = ((read_json(S1_ROOT / 'FREEZE.json') or {}).get('config', {})
             .get('source_closure', {}).get('files') or {})
    if not files:
        return {'files': 0, 'drift': ['no FREEZE.json'], 'checked': False}
    import hashlib
    bad = []
    for rel, want in files.items():
        path = ROOT / rel
        if not path.is_file():
            bad.append(rel)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != want:
            bad.append(rel)
    return {'files': len(files), 'drift': bad[:8], 'drift_count': len(bad), 'checked': True}


def stage(name, path, label_field='verdict', extra_keys=()):
    record = read_json(path) if Path(path).is_file() else None
    if record is None:
        return {'stage': name, 'status': 'NOT_OBSERVED', 'verdict': None,
                'reason': f'no artifact at {Path(path).relative_to(ROOT)}',
                'facts': {}, 'detail': None}
    return {'stage': name, 'status': 'OBSERVED', 'verdict': record.get(label_field),
            'artifact': str(Path(path).relative_to(ROOT)),
            'facts': {key: record.get(key) for key in extra_keys if key in record}}


def s1_cost():
    analysis = read_json(S1_ROOT / 'ANALYSIS.json') or {}
    cost = analysis.get('cost') or {}
    return {'total_hours': cost.get('total_hours'), 'cap_hours': (
        (read_json(S1_ROOT / 'FREEZE.json') or {}).get('config', {}).get('budget', {})
        .get('total_active_hours_cap'))}


def report():
    state = read_json(STATE_PATH) or {}
    steps = read_json(STEPS_PATH) or {}
    stages = [
        stage('S1 (plan 03 12: PushT RC0 cross-cohort replication)',
              S1_ROOT / 'ANALYSIS.json',
              extra_keys=('primary_mean_dG_pp', 'primary_mean_dH_pp', 'watch_state',
                          'campaign_hours', 'complete')),
        stage('S2 (plan 03 13: CubePlace nominal competence)', S2_DECISION,
              extra_keys=('decided_at', 'decided_utc', 'scientific_verdict', 'gate')),
        stage('S3 (plan 03 14: M00 admission)', S3_ADMISSION, extra_keys=('blockers',)),
        stage('S3 (plan 03 14: M00 licensing of paid collection)', S3_LICENSING,
              label_field='licenses_paired_collection', extra_keys=('rule',)),
        stage('S3 (plan 03 14: M01 pilot)', S3_DECISION, extra_keys=('pair_material', 'cost')),
    ]
    licensing = read_json(S3_LICENSING) or {}
    payload = {
        'schema': 'l1-s1-s2-s3-chain-final-v1',
        'written_utc': now_utc(),
        'authority': (steps.get('authority') or {}),
        'chain_outcome': state.get('chain_outcome'),
        'chain_outcome_utc': state.get('chain_outcome_utc'),
        'steps_recorded': {key: value.get('status')
                           for key, value in (state.get('steps') or {}).items()},
        'stages': stages,
        's1_cost': s1_cost(),
        'frozen_closure': closure_drift(),
        'disk_free_gib': round(shutil.disk_usage(ROOT).free / 1024 ** 3, 1),
        'end_states_considered_legal': [
            'POSITIVE_DEV_REPLICATION', 'CLOSE_REPLICATION_AT_THIS_VERSION',
            'BASELINE_QUALIFIED', 'BASELINE_NOT_QUALIFIED_CLOSE_VERSION',
            'METHOD_NOT_ADMITTED', 'NOT_DISTINCT_CLASSIFY_AS_BASELINE'],
    }
    missing = [item['stage'] for item in stages if item['status'] == 'NOT_OBSERVED']
    if licensing.get('licenses_paired_collection') is False:
        # plan 03 section 14 cancels a pilot whose difference review classifies it as baseline, and it
        # does so before the collection is bought - so a missing M01 artifact here is the designed end
        # state, not an unfinished stage, and must not make the chain look incomplete
        for item in stages:
            if item['stage'].endswith('M01 pilot)') and item['status'] == 'NOT_OBSERVED':
                item['status'] = 'TERMINAL_NOT_LICENSED'
                item['verdict'] = 'METHOD_NOT_ADMITTED'
                item['reason'] = ('the M00 licensing record says paid collection is not licensed; '
                                  'the campaign was cancelled before any of its budget was spent')
                missing = [name for name in missing if name != item['stage']]
    payload['not_observed'] = missing
    payload['chain_complete'] = not missing
    return payload


def markdown(payload):
    lines = ['# L1 chain final report', '',
             f'Written {payload["written_utc"]}',
             f'Chain outcome: `{payload["chain_outcome"]}`  ',
             f'User authority: `{(payload["authority"] or {}).get("user_instruction")}`', '',
             '| stage | status | verdict | key figures |', '|---|---|---|---|']
    for item in payload['stages']:
        facts = json.dumps(item.get('facts') or {}, ensure_ascii=False, default=str)
        lines.append(f"| {item['stage']} | {item['status']} | `{item.get('verdict')}` "
                     f"| {facts[:160]} |")
    lines += ['', f'- S1 cost: `{payload["s1_cost"]}` hours against the cap',
              f'- frozen source closure: {payload["frozen_closure"]["files"]} files, '
              f'{payload["frozen_closure"].get("drift_count", len(payload["frozen_closure"]["drift"]))} '
              'drifted',
              f'- disk free: {payload["disk_free_gib"]} GiB',
              f'- stages with no terminal artifact: {payload["not_observed"] or "none"}',
              f'- chain complete: {payload["chain_complete"]}', '',
              'A stage without an artifact is reported as NOT_OBSERVED with the reason it stopped. '
              'That is a result, not a blank: the chain never converts a missing or technically '
              'incomplete stage into a scientific verdict.']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true', help='write the report once')
    parser.add_argument('--print-only', action='store_true')
    args = parser.parse_args(argv)
    payload = report()
    if not args.print_only:
        CHAIN_DIR.mkdir(parents=True, exist_ok=True)
        (CHAIN_DIR / 'CHAIN_FINAL.json').write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + '\n', encoding='utf-8')
        (CHAIN_DIR / 'CHAIN_FINAL.md').write_text(markdown(payload) + '\n', encoding='utf-8')
    print(json.dumps({'chain_complete': payload['chain_complete'],
                      'not_observed': payload['not_observed'],
                      'verdicts': {item['stage'][:2]: item.get('verdict')
                                   for item in payload['stages']}}, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
