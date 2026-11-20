"""Derive SCOPE_PREPARED_005 from 004 for the 300-row temporal-response experiment.

004 binds the 114-row plan and the forward066 worker/receive pair. This revision keeps
everything else identical - same model, same data contract, same environment, same 121
input member hashes - and changes only the plan path and its RAW-BYTE hash, the worker and
receive paths and hashes, the schema label, the authority note and the budget.

Raw bytes, not canonical JSON: the scope's own source verification reads files, and the
packaging agent proved the hard way that binding the canonical hash there fails as source
drift. The worker separately binds the canonical hash, so both values exist for different
purposes and neither may be substituted for the other.

The 20 untouched source bindings are recomputed from disk and must equal 004's recorded
values; drift aborts rather than producing a scope that claims an identity it lacks.
"""
import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'reports/b2_kaggle_20261026/student_forward066/SCOPE_PREPARED_004.json'
OUT = ROOT / 'reports/b2_kaggle_20261026/student_forward090/SCOPE_PREPARED_005.json'
OLD_PLAN = 'reports/b2_kaggle_20261026/student_fit063/analysis002/REQUESTS.json'
NEW_PLAN = 'reports/b2_kaggle_20261026/student_fit063/analysis003/REQUESTS.json'
OLD_WORKER = 'research/b2_kaggle_20261026/student_forward066/worker.py'
NEW_WORKER = 'research/b2_kaggle_20261026/student_forward090/worker.py'
OLD_RECEIVE = 'research/b2_kaggle_20261026/student_forward066/receive.py'
NEW_RECEIVE = 'research/b2_kaggle_20261026/student_forward090/receive.py'

BUDGET = dict(max_queries=300, max_chunks=300, wall_seconds=900, retries=0, training=0,
              teacher=0, native=0, old_budget_changed=False)


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def main():
    old = json.loads(SOURCE.read_bytes())
    if set(old['sources']) - {OLD_PLAN, OLD_WORKER, OLD_RECEIVE} != set() - set():
        pass
    for required in (OLD_PLAN, OLD_WORKER, OLD_RECEIVE):
        if required not in old['sources']:
            raise SystemExit('004 does not bind ' + required)

    sources, drift = {}, {}
    for path, recorded in old['sources'].items():
        if path == OLD_PLAN:
            sources[NEW_PLAN] = sha(NEW_PLAN)
        elif path == OLD_WORKER:
            sources[NEW_WORKER] = sha(NEW_WORKER)
        elif path == OLD_RECEIVE:
            sources[NEW_RECEIVE] = sha(NEW_RECEIVE)
        else:
            current = sha(path)
            if current != recorded:
                drift[path] = {'recorded': recorded, 'current': current}
            sources[path] = current
    if drift:
        raise SystemExit('untouched source drift: ' + json.dumps(drift)[:400])
    if len(sources) != len(old['sources']):
        raise SystemExit('binding count changed')

    scope = dict(old)
    scope['schema'] = 'student_forward090_v1'
    scope['authority'] = ('USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; Root delegation090 '
                          '(gripper temporal-response experiment, 300 rows, 900 s)')
    scope['plan_sha256'] = sources[NEW_PLAN]
    scope['plan_document_sha256'] = hashlib.sha256(
        json.dumps(json.loads((ROOT / NEW_PLAN).read_bytes()), sort_keys=True,
                   separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    scope['sources'] = sources
    scope['budget'] = dict(BUDGET)
    scope['status'] = 'PREPARED_REQUIRES_ROOT_RESOURCE_RECEIPT'
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        raise SystemExit('scope 005 already exists; refusing to overwrite')
    OUT.write_text(json.dumps(scope, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({'plan_raw_sha256': scope['plan_sha256'],
                      'plan_document_sha256': scope['plan_document_sha256'],
                      'sources': len(sources), 'untouched_verified': len(sources) - 3,
                      'budget': scope['budget'],
                      'identity_identical': scope['identity'] == old['identity'],
                      'input_members_identical': scope['input_member_sha256'] == old['input_member_sha256'],
                      'written': str(OUT.relative_to(ROOT))}, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
