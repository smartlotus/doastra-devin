"""Build a deterministic missing-only read plan from the accepted CPU001 receipt.

Offline metadata only: does not open accepted projections, raw archives or grants.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
INDEX = ROOT / 'reports/project_status_20261028/act_expert_projection001/SOURCE_INDEX.json'
ACCEPTANCE = ROOT / 'reports/project_status_20261028/continuation_1030/CPU_PARTIAL_ACCEPTANCE.json'
INDEX_SHA = '899dc3afd6cc204875abe1cf4ac62670323fa053feb565f865e3f824bf9c73af'
ACCEPTANCE_SHA = '2fc70b4dc816c5e2c63209e9a17c2962a455ff9edd6656987540d2b46ccc5251'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    if sha(INDEX) != INDEX_SHA or sha(ACCEPTANCE) != ACCEPTANCE_SHA:
        raise ValueError('Exact original index/accepted partial receipt required')
    index = json.loads(INDEX.read_bytes())
    accepted = json.loads(ACCEPTANCE.read_bytes())
    records = index['episodes']
    roots = [r['root'] for r in records]
    done = [r['root'] for r in accepted['projections']]
    missing = accepted['missing_roots']
    if not (len(roots) == len(set(roots)) == 96 and len(done) == len(set(done)) == 31
            and len(missing) == len(set(missing)) == 65
            and not set(done) & set(missing) and set(done) | set(missing) == set(roots)
            and accepted['provider_status'] == 'ERROR' and accepted['automatic_replay'] is False
            and accepted['submission']['kernel_id'] == 141262914
            and accepted['submission']['version'] == 1):
        raise ValueError('CPU001 terminal/partition identity differs')
    rows = [r for r in records if r['root'] in set(missing)]
    if [r['root'] for r in rows] != missing:
        raise ValueError('Missing order differs from fixed index')
    bins = [[] for _ in range(4)]
    sizes = [0] * 4
    ordinal = {r['root']:i for i,r in enumerate(records)}
    for row in sorted(rows, key=lambda r:(-r['raw']['bytes'], ordinal[r['root']])):
        j = min(range(4), key=lambda k:(sizes[k], k))
        bins[j].append(row)
        sizes[j] += row['raw']['bytes']
    seconds_per_byte = accepted['worker_seconds'] / accepted['worker_full_verified_original_tar_bytes']
    shards = []
    for j, group in enumerate(bins):
        group.sort(key=lambda r:ordinal[r['root']])
        shards.append(dict(shard_id=f'missing65_{j+1:02d}', roots=[r['root'] for r in group],
                           root_count=len(group), original_tar_bytes=sizes[j],
                           projected_seconds_at_cpu001_average=sizes[j]*seconds_per_byte))
    return dict(schema='act.expert96.missing65-plan.v1', status='OFFLINE_DRAFT_NOT_SUBMITTED',
                source_index_sha256=INDEX_SHA, prior_acceptance_sha256=ACCEPTANCE_SHA,
                prior_acceptance_path=ACCEPTANCE.relative_to(ROOT).as_posix(),
                prior_submission=accepted['submission'], prior_provider_status='ERROR',
                accepted_roots=done, missing_roots=missing, missing_original_tar_bytes=sum(sizes),
                missing_states=sum(r['steps']+1 for r in rows), missing_actions=sum(r['steps'] for r in rows),
                missing_originals=[dict(root=r['root'], ordinal=r['ordinal'], raw=r['raw']) for r in rows],
                partition='LPT descending original bytes; tie original ordinal; least-loaded shard; within-shard original order',
                shards=shards, worker_seconds=900, subprocess_seconds=990, provider_seconds=1200,
                max_submissions=4, total_worker_cap_seconds=3600, total_provider_cap_seconds=4800,
                automatic_replay=False, fresh_original_grant_per_submission=True,
                model_calls=0, native_calls=0, training_updates=0, gpu=False,
                original_geometry_unchanged=True, scientific_comparison_executed=False)


if __name__ == '__main__':
    value = build()
    with (HERE/'PLAN.json').open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(status=value['status'], shards=value['shards'], plan_sha256=sha(HERE/'PLAN.json'))))
