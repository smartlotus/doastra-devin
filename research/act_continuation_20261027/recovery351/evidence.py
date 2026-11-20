"""Offline recovery acceptance, never reconstruction of historical COMMITs."""
import argparse
import copy
import json
from pathlib import Path
from research.pusht_formal_eval_20261024.ledger import digest, read, file_sha, durable_new
from research.pusht_formal_eval_20261024.design import matrix
from research.act_eval_resume_20261024 import restore
from research.act_continuation_20261027 import recovered_audit

PLAN = 'reports/act_eval_resume_20261024/RESTORE_PLAN_001.json'
REPORT = 'reports/act_continuation_20261027'
UNKNOWN = [matrix()[0]['id'], matrix()[32]['id']]
ELIGIBLE = [u['id'] for u in matrix()[33:]]
ELIGIBLE_SHA = '4495c520a6f7e7d90fa494219fc80901160a8652b7696aa2fe3db732cdce489f'


def require(value, message):
    if not value:
        raise ValueError(message)


def reference(root, path):
    root = Path(root).resolve()
    path = Path(path).resolve()
    return dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size,
                sha256=file_sha(path))


def checked(root, ref):
    root = Path(root).resolve()
    path = (root / ref['path']).resolve()
    path.relative_to(root)
    require(path.is_file() and path.stat().st_size == ref['bytes'] and
            file_sha(path) == ref['sha256'], 'Evidence bytes differ: ' + ref['path'])
    return path


def validate_shape(value):
    require(value['schema'] == 'ACT_RECOVERY351_INHERITANCE_V1', 'Recovery schema')
    require(value['denominator'] == 384 and value['unknown'] == UNKNOWN and
            value['eligible'] == ELIGIBLE and digest(value['eligible']) == ELIGIBLE_SHA,
            'Exact two UNKNOWN and ordered351 partition')
    inherited = value['inherited']
    require(len(inherited) == 31 and [r['unit'] for r in inherited] ==
            [u['id'] for u in matrix()[1:32]], 'Exact31 inherited identities; no duplicate/foreign evidence')
    require([r['kind'] for r in inherited] == ['ORIGINAL_COMMIT'] * 7 +
            ['RECOVERED_MEASUREMENT'] * 24, 'Distinct original and recovered provenance')
    require(len({r['provider_id'] for r in inherited[7:]}) == 24, 'Duplicate recovered provider')
    for unit, item in zip(matrix()[1:32], inherited):
        row = item['row']
        require(all(row.get(k) == v for k, v in unit.items()), 'Inherited result identity')
        require(item['outcome'] in ('SUCCESS', 'FAILURE') and
                row['success'] == (item['outcome'] == 'SUCCESS'), 'Measured outcome')
        require(item['original_commit_recovered'] == (item['kind'] == 'ORIGINAL_COMMIT'),
                'No reconstructed old COMMIT')
    require(len(value['assets']) == len({r['path'] for r in value['assets']}), 'Duplicate evidence path')
    require(value['qualification_queries_already_spent'] == 12, 'Preserve qualification spend')


def prepare(root, output, *, accepted_utc):
    """Full CPU audit against originals; write one new recovery acceptance."""
    root = Path(root).resolve()
    require(isinstance(accepted_utc, str) and bool(accepted_utc), 'Explicit acceptance time')
    plan_path = root / PLAN
    plan = read(plan_path)
    restore.validate_plan(root, plan)
    bases = [root / REPORT / name for name in ('provider_readback001', 'provider_readback003')]
    listing = root / REPORT / 'provider_listing001/LISTING.json'
    audited = recovered_audit.run(bases, listing)
    require(audited['downloaded_verified_object_count'] == 50 and
            audited['listed_objects_not_in_this_snapshot'] == 0 and
            audited['prefix_analysis']['results_are_exact_first24'] and
            audited['prefix_analysis']['opens_are_exact_first25'], 'Full original50 prefix required')
    refs = {r['path']: r for r in plan['metadata']}
    def add(path):
        ref = reference(root, path)
        refs[ref['path']] = ref
        return ref
    add(plan_path)
    add(listing)
    add(listing.with_name('LISTING.private.json'))
    add(recovered_audit.PACKET)
    for ref in plan['successor_manifest']['evidence'].values():
        add(checked(root, ref))
    for name in audited['sequential_source_sha256']:
        if not name.startswith('native/'):
            add(root / name)
    for name in ('recovered_audit.py', 'audit.py', 'integration.py', 'recovery_readonly.py'):
        add(root / 'research/act_continuation_20261027' / name)
    add(Path(__file__))
    rows = []
    old = root / plan['predecessor_run'] / 'RETURNED/work/evaluation/episodes'
    for unit in plan['completed_units']:
        path = old / digest(unit['id']) / 'COMMIT.json'
        commit = read(path)
        rows.append(dict(unit=unit['id'], kind='ORIGINAL_COMMIT', original_commit_recovered=True,
                         outcome=commit['outcome'], row=commit['row'], original=add(path)))
    objects = {r['unit']: r for r in audited['objects'] if r['kind'] == 'RESULT'}
    audited_rows = {r['unit']: r for r in audited['episodes']}
    for unit in matrix()[8:32]:
        obj = objects[unit['id']]
        raw = recovered_audit.members(root / obj['path'], recovered_audit.EPISODE_FILES)
        row = json.loads(raw['RESULT.json'])
        rows.append(dict(unit=unit['id'], kind='RECOVERED_MEASUREMENT', original_commit_recovered=False,
                         outcome=row['outcome'], row=row, provider_id=obj['file_id'],
                         provider=obj, original=add(root / obj['path']),
                         member_sha256=audited_rows[unit['id']]['member_sha256']))
    for obj in audited['objects']:
        add(root / obj['path'])
        add((root / obj['path']).with_name('READBACK.json'))
    value = dict(schema='ACT_RECOVERY351_INHERITANCE_V1', accepted_utc=accepted_utc,
                 denominator=384, contract=plan['contract'], decision=plan['decision'],
                 original_plan=reference(root, plan_path), inherited=rows, unknown=UNKNOWN,
                 eligible=ELIGIBLE, eligible_sha256=ELIGIBLE_SHA, assets=list(refs.values()),
                 historical_costs=dict(recovered24=audited['validated_episode_costs'],
                     recovered24_native=audited['validated_episode_native_charged'],
                     original7=[r['row']['counters'] for r in rows[:7]],
                     unknown_actual_costs={unit: None for unit in UNKNOWN}),
                 qualification_queries_already_spent=12,
                 qualification004=audited['qualification'], context=audited['context'],
                 original_ledger_reconstructed=False, exposure_clearance=False,
                 scientific_calls=0)
    validate_shape(value)
    output = Path(output).resolve()
    output.relative_to(root / REPORT / 'recovery351')
    durable_new(output, value)
    return reference(root, output)


class Evidence:
    """Validated immutable snapshot; caller freezes its file reference in scope."""
    def __init__(self, root, ref):
        self.root = Path(root).resolve()
        self.ref = copy.deepcopy(ref)
        self.value = read(checked(self.root, ref))
        validate_shape(self.value)
        for asset in self.value['assets']:
            checked(self.root, asset)
        for item in self.value['inherited']:
            path = checked(self.root, item['original'])
            if item['kind'] == 'ORIGINAL_COMMIT':
                commit = read(path)
                require(commit['row'] == item['row'] and commit['outcome'] == item['outcome'], 'Original commit row')
            else:
                raw = recovered_audit.members(path, recovered_audit.EPISODE_FILES)
                require(json.loads(raw['RESULT.json']) == item['row'] and
                        {k: recovered_audit.m.sha(v) for k, v in raw.items()} == item['member_sha256'],
                        'Recovered receipt versus actual members')
        self.identity = digest(self.value)

    def unchanged(self):
        require(digest(self.value) == self.identity, 'In-memory evidence changed')
        checked(self.root, self.ref)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--accepted-utc', required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.root, a.output, accepted_utc=a.accepted_utc)))
