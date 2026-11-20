"""Offline original-byte audit and conservative ACT004 exposure inventory."""
import json
from pathlib import Path
from . import integration as m


def digest(value):
    # Exact original ledger.digest serialization (spaces are significant).
    return m.sha(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def audit():
    root = m.ROOT
    output = root / '.runtime/act_eval_suffix_kaggle_20261026/prospective_mainline004_native_output004'
    log = root / '.runtime/act_eval_suffix_kaggle_20261026/prospective_mainline004_persisted_log001'
    index = json.loads((root / 'reports/act_eval_suffix_kaggle_20261026/prospective_mainline004_failure001/LOCAL_EVIDENCE.json').read_bytes())
    files = []
    for row in index['files']:
        path = output / row['path']
        raw = path.read_bytes()
        if len(raw) != row['bytes'] or m.sha(raw) != row['sha256']:
            raise ValueError('Original provider output differs')
        files.append(dict(path=path.relative_to(root).as_posix(), bytes=len(raw), sha256=m.sha(raw)))
    receipt = json.loads((log / 'RESULT.json').read_bytes())
    for name, key in [('RESPONSE.private.json', 'response_sha256'), ('BEFORE.private.json', 'before_sha256'), ('AFTER.private.json', 'after_sha256')]:
        raw = m.pinned(log / name, receipt[key])
        files.append(dict(path=(log / name).relative_to(root).as_posix(), bytes=len(raw), sha256=m.sha(raw)))
    final = json.loads((output / 'act_mainline002/FINAL.json').read_bytes())
    plan_path = root / 'reports/act_eval_resume_20261024/RESTORE_PLAN_001.json'
    plan_raw = m.pinned(plan_path, '12e460c66d6d855a0bab67277dd364dea25e2e2501ddb6772cf5ac3d456b8a43')
    plan = json.loads(plan_raw)
    if digest(plan['successor_manifest']) != final['continuation_sha256']:
        raise ValueError('Actual004 continuation differs from original plan')
    contract_sha = digest(plan['contract'])
    if contract_sha != plan['successor_manifest']['contract_sha256']:
        raise ValueError('Original contract differs')
    completed = {x['id'] for x in plan['completed_units']}
    candidates = [x for x in plan['successor_manifest']['suffix'] if x['id'] not in completed]
    if len(candidates) != 376 or candidates[0] != plan['next_unit']:
        raise ValueError('Original remaining set differs')
    # These are search identities, not receipts or proof that any object exists.
    objects = []
    for unit in candidates:
        objects.append(dict(unit=unit, generations={kind: 'eval384_'+digest([contract_sha, unit['id'], kind]) for kind in ('OPEN', 'RESULT')}))
    qualification_generation = 'eval384-qualification-'+digest([
        plan['contract'], plan['decision'], plan['successor_manifest']['continuation_id'], final['deployment_identity']])
    payload = m.original_payload()
    result = dict(status='ACT004_EXPOSURE_UNRESOLVED_NO_LAUNCH', provider=receipt['submission'],
        original_notebook_sha256=m.OLD_SHA, source_packet_sha256=final['context']['source_packet_sha256'],
        continuation_sha256=final['continuation_sha256'], contract_sha256=contract_sha,
        restore_plan_sha256=m.sha(plan_raw), original_worker_base=payload['config']['worker_base'],
        historical_counts=plan['expected_counts'], actual004_additional_counts=None,
        potential_episode_count=376, potential_units=candidates,
        potential_units_canonical_sha256=digest(candidates), next_legal_case=None,
        order_candidate_only=plan['next_unit'], historical_unknown=plan['successor_manifest']['historical_unknown'],
        search_only_objects=objects, qualification_generation_search_only=qualification_generation,
        qualification_execution_counts=None, provider_calls=0, evidence=files,
        objects_existence_verified=False, release_verified=False)
    return result


if __name__ == '__main__':
    m.REPORT.mkdir(parents=True, exist_ok=True)
    result = audit()
    with (m.REPORT / 'EXPOSURE.json').open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: result[k] for k in ('status', 'potential_episode_count', 'potential_units_canonical_sha256', 'next_legal_case')}))
