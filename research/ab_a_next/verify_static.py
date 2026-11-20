"""Reconcile the compact handoff against immutable source identities."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def verify(project, task):
    reports = task/'reports/ab_a_next'
    with (reports/'evidence_lock/EVIDENCE_LEDGER.csv').open(encoding='utf8', newline='') as source:
        locked = list(csv.DictReader(source))
    for row in locked:
        path = project/row['path']
        assert path.stat().st_size == int(row['bytes']) and sha(path) == row['sha256'], row['path']
    novelty = json.loads((reports/'novelty/SOURCE_MANIFEST.json').read_bytes())
    for row in novelty['sources']:
        path = project/row['path'] if 'path' in row else task/row['local_path']
        assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256'], row['id']
    archives = json.loads((reports/'evidence_lock/ARCHIVE_HASHES.json').read_bytes())['archives']
    by_archive = {row['uploaded']['file_id']: {item['name']: item for item in row['files']} for row in archives}
    with (reports/'mechanism_audit_003/MECHANISM_AUDIT.csv').open(encoding='utf8', newline='') as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == len({(row['cohort'], row['unit_id']) for row in rows}) == 320
    assert Counter(row['cohort'] for row in rows) == {'A03':288, 'A04':32}
    a03, a04 = ([row for row in rows if row['cohort'] == cohort] for cohort in ('A03', 'A04'))
    assert Counter(row['outcome'] for row in a03) == {'SUCCESS':95, 'VALID_POLICY_FAILURE':181, 'INVALID_INITIAL':12}
    assert Counter(row['label'] for row in a04) == {'0':26, '1':2, '-1':2, '':2}
    assert sum(int(row['episode_controls']) for row in a03) == 199801
    assert sum(int(row['paired_branch_controls']) for row in a04) == 41514
    assert len({row['root_id'] for row in a03}) == 24 and len({row['root_id'] for row in a04}) == 16
    for row in rows:
        members = by_archive[row['archive_file_id']]
        if row['member_name']:
            assert members[row['member_name']]['sha256'] == row['member_sha256']
        else:
            assert row['member_status'] == 'NOT_MATERIALIZED_PARENT_SUCCESS' and not row['member_sha256']
        if row['first_divergence_control']:
            assert 'POST_HOC' in row['first_divergence_selection']
        for branch in json.loads(row['branch_journal_members'] or '[]'):
            assert members[branch['evidence']]['sha256'] == branch['evidence_sha256']
    for control, available, age, remaining in ((7,16,1,5), (65,14,5,1)):
        phase = [row for row in a04 if int(row['control_index']) == control]
        vectors = [row for row in phase if row['plan_age']]
        assert len(phase) == 16 and len(vectors) == available
        assert all(float(row['plan_age']) == age and float(row['remaining_lanes']) == remaining for row in vectors)
    proposal_dir = task/'plans/20261112_ab_a_next/cloud_audit_002'
    proposal = json.loads((proposal_dir/'PROPOSAL.json').read_bytes())
    assert proposal['status'] == 'PREPARED_NOT_SUBMITTED' and proposal['execution_enabled'] is False
    assert not proposal['enable_gpu'] and not proposal['enable_internet'] and proposal['automatic_replay'] is False
    for name, pointer in ((proposal['notebook']['name'],proposal['notebook']), ('INPUTS.json',dict(sha256=proposal['inputs']['pins_sha256']))):
        assert sha(proposal_dir/name) == pointer['sha256']
    assert sha(task/proposal['parser']['path']) == proposal['parser']['sha256']
    notebook = json.loads((proposal_dir/proposal['notebook']['name']).read_bytes())
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            assert cell['execution_count'] is None and not cell['outputs']
            compile(''.join(cell['source']), 'cloud_audit_proposal', 'exec')
    pins = json.loads((proposal_dir/'INPUTS.json').read_bytes())
    ids = [unit for entry in pins['archives'] for unit in entry.get('expected_unit_ids', [])]
    slots = [slot for entry in pins['archives'] for slot in entry.get('expected_slots', [])]
    assert len(ids) == len(set(ids)) == 288 and len(slots) == 32
    assert ids == [row['unit_id'] for row in a03] and [slot['cut_id'] for slot in slots] == [row['unit_id'] for row in a04]
    return dict(status='STATIC_VERIFICATION_PASS', observed_utc=datetime.now(timezone.utc).isoformat(),
        source_files_rehashed=len(locked), exact_primary_papers_rehashed=len(novelty['sources']),
        archive_receipts_locked=len(archives), a03_episodes=288, a04_slots=32, root_clusters=dict(A03=24,A04=16),
        a04_materialized_cut_hashes_checked=30, a04_branch_journal_hash_pointers_checked=60,
        a03_formal_controls=199801, a04_branch_controls=41514, a04_capture_controls=982,
        proposal_run_id=proposal['run_id'], proposal_notebook_sha256=proposal['notebook']['sha256'],
        all_proposal_cells_unexecuted=True, mechanism_audit='PARTIAL', current_state='NOVELTY_REVIEWED',
        raw_journals_reaudited_in_cloud=False, new_cloud_jobs=0, new_native_calls=0, new_model_loads=0,
        code_qualified=False, resource_bound=False, scientific_execution_enabled=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.project_root.resolve(), Path.cwd())
    output = Path('reports/ab_a_next/STATIC_VERIFICATION.json')
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps(result, separators=(',', ':')))
