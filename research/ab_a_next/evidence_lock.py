"""Lock AB11.12 evidence from an explicit list of compact, immutable inputs."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


FOLDER_ID = '1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am'
A03_CONTRACT = 'b5f666e4541b890ce8d7e6c29f3dd9d824d423ae73716c86ac6e446767d2d9e0'


def digest(body):
    return hashlib.sha256(body).hexdigest()


def write_json(path, value):
    body = (json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)+'\n').encode()
    if len(body) > 256*1024:
        raise ValueError(f'Compact evidence exceeds its bound: {path.name}')
    with path.open('xb') as stream:
        stream.write(body)


def lock(project, task):
    old = project/'.runtime/ab_a_native_env'
    cloud = project/'.runtime/ab_a_cloud'
    output = task/'reports/ab_a_next/evidence_lock'
    if output.exists():
        raise FileExistsError('Preserve the existing evidence lock')
    entries = []

    def source(path, role):
        body = path.read_bytes()
        entries.append(dict(path=path.relative_to(project).as_posix(), role=role,
                            bytes=len(body), sha256=digest(body), status='HASH_VERIFIED'))
        return body

    def read(path, role):
        return json.loads(source(path, role))

    documents = [
        old/'reports/ab_a/A03/full_matrix_001/A03_REPORT.md',
        old/'reports/ab_a/A03/A03_INDEPENDENT_REVIEW.md',
        old/'reports/ab_a/A03/MOTION_SUMMARY_FULL.json',
        old/'reports/ab_a/A04/formal_002/A04_REPORT.md',
        old/'reports/ab_a/A04/A04_NEXT_DIRECTION_MEMO_001.md',
        old/'reports/ab_a/A04/A04_JOURNAL_INTERPRETATION_001.json',
        project/'reports/ab_shared/novelty/NOVELTY_MATRIX.md',
        project/'reports/ab_shared/novelty/NOVELTY_REVIEW.json',
        project/'reports/ab_shared/novelty/SOURCE_MANIFEST.json',
        project/'plans/20261107_ab_research_v1/shared/COORDINATION.md',
        project/'plans/20261107_ab_research_v1/shared/EVIDENCE_AND_LITERATURE.md',
    ]
    for path in documents:
        source(path, 'PLAN_REFERENCED_EVIDENCE')
    plan_files = ('README (1).md', 'AB_A_EXECUTOR_PLAN.md', 'AB_A_HUMAN_PLAN.md', 'EVIDENCE_INDEX.md')
    plan_bodies = {name: source(project/'webhelp/AB11.12'/name, 'USER_PLAN_V2') for name in plan_files}
    contract = read(cloud/'ab_a_a03_mechanism_20261111/CONTRACT.json', 'A03_FROZEN_CONTRACT')
    if contract['contract_id'] != A03_CONTRACT:
        raise ValueError('Unexpected A03 scientific contract')
    analysis = read(old/'reports/ab_a/A03/full_matrix_001/A03_ANALYSIS.json', 'A03_COMPLETE_ANALYSIS')
    closeout = read(old/'reports/ab_a/A04/A04_CLOSEOUT_001.json', 'A04_FINAL_CLOSEOUT')
    a04 = read(old/'reports/ab_a/A04/FORMAL_ACCEPTANCE_002.json', 'A04_FORMAL_ACCEPTANCE')
    a04_freeze = read(cloud/'ab_a_a04_pair_20261111_002/FREEZE.json', 'A04_FROZEN_CONTRACT')
    a02 = read(old/'reports/ab_a/A02/INTERFACE_CLOUD_ACCEPTANCE_002.json', 'A02_ENGINEERING_ACCEPTANCE')
    accepted_shards = []
    archives = []

    def archive(accepted, receipt):
        uploaded, manifest = receipt['uploaded'], receipt['archive']
        if (accepted['automatic_replay'] is not False or receipt['automatic_replay'] is not False
                or uploaded['provider_readback'] != 'FULL_BYTE_SHA256_PASS'
                or accepted['archive'] != uploaded or receipt['folder_id'] != FOLDER_ID
                or accepted['compute']['provider_status'] != 'COMPLETE'
                or accepted['compute'] != receipt['compute']
                or any(manifest[key] != uploaded[key] for key in ('name', 'bytes', 'sha256'))):
            raise ValueError('Archive acceptance differs from its full-byte receipt')
        files = manifest['files']
        if len({row['name'] for row in files}) != len(files):
            raise ValueError('Archive member manifest contains duplicates')
        archives.append(dict(run_id=receipt['run_id'], compute=accepted['compute'],
            folder_id=receipt['folder_id'], uploaded=uploaded, files=files,
            member_count=len(files), total_member_bytes=sum(row['bytes'] for row in files),
            proof_scope='Persisted full-byte cloud acceptance revalidated from compact receipts',
            archive_downloaded_to_host=False, automatic_replay=False))

    for index in range(1, 5):
        folder = cloud/f'ab_a_a03_mechanism_20261111_{index:03}/ci_publisher'
        accepted = read(folder/'ACCEPTANCE.json', 'A03_SHARD_ACCEPTANCE')
        receipt = read(folder/'AB_A_DRIVE_RECEIPT.json', 'A03_ARCHIVE_MANIFEST')
        if accepted['result']['contract_id'] != A03_CONTRACT:
            raise ValueError('A03 shard belongs to another contract')
        accepted_shards.append(accepted)
        archive(accepted, receipt)
    for index in (1, 2):
        folder = cloud/f'ab_a_a04_pair_20261111_{index:03}/ci_publisher'
        accepted = a04 if index == 2 else read(folder/'ACCEPTANCE.json', 'A04_QUALIFICATION_ACCEPTANCE')
        receipt = read(folder/'AB_A_DRIVE_RECEIPT.json', 'A04_ARCHIVE_MANIFEST')
        archive(accepted, receipt)
    a03_rows = [row for accepted in accepted_shards for row in accepted['result']['episodes']]
    outcomes = Counter(row['status'] for row in a03_rows)
    if (len(a03_rows) != 288 or len({row['unit_id'] for row in a03_rows}) != 288
            or outcomes != Counter(SUCCESS=95, VALID_POLICY_FAILURE=181, INVALID_INITIAL=12)
            or analysis['status'] != 'COMPLETE_DESCRIPTIVE'
            or len(analysis['shadow_pairs']) != 48 or any(row['status'] != 'EQUAL' for row in analysis['shadow_pairs'])):
        raise ValueError('A03 denominator or shadow reconciliation differs')
    pairs = analysis['h6_h1_pairs']
    if sum(row['counts']['h6_rescue'] for row in pairs) != 23 or sum(row['counts']['h6_loss'] for row in pairs) != 1:
        raise ValueError('A03 paired descriptive outcome differs')
    result = a04['result']
    rows = result['pair_labels']['rows']
    labels = Counter(row['label'] for row in rows)
    if (len(rows) != 32 or labels != Counter({0: 26, -1: 2, 1: 2, None: 2})
            or closeout['status'] != 'A04_INCONCLUSIVE_CLOSED_AT_THIS_VERSION'
            or result['binding'] != a04_freeze['spec']['binding']
            or result['counts']['pending'] is not None
            or result['counts']['counts']['optimizer_updates'] != 2000
            or [row['seed'] for row in result['training']['endpoints']] != [1961, 1962]):
        raise ValueError('A04 final labels, training or frozen identity differs')
    if sum(branch.get('completed_controls', 0) for row in rows for branch in row['branches'].values()) != result['counts']['counts']['branch_controls']:
        raise ValueError('A04 branch controls do not reconcile')
    validation = closeout['fitted']['validation']
    if (not all(value > validation['zero_predictor_mse'] for value in validation['seed_validation_mse'])
            or validation['seed_paired_validation_gain'] != [0., 0.]):
        raise ValueError('A04 frozen validation result differs')
    versions = {name: subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
                for name, path in (('project_checkout', project), ('closed_a_checkout', old), ('audit_checkout', task))}
    timestamp = datetime.now(timezone.utc).isoformat()
    output.mkdir(parents=True)
    plan_output = task/'plans/20261112_ab_a_next/source'
    plan_output.mkdir(parents=True)
    for name, body in plan_bodies.items():
        with (plan_output/name).open('xb') as stream:
            stream.write(body)
    with (output/'EVIDENCE_LEDGER.csv').open('x', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('path', 'role', 'bytes', 'sha256', 'status'))
        writer.writeheader()
        writer.writerows(entries)
    write_json(output/'ARCHIVE_HASHES.json', dict(schema='ab-a-next-archive-lock-v1', observed_utc=timestamp,
        destination_folder_id=FOLDER_ID, archives=archives, large_artifacts_stay_in_cloud=True))
    artifacts = {row['role']: row['path'] for row in entries}
    claims = [
        dict(claim='A01 distinct testable candidate', status='CANDIDATE_DEFINITION_ONLY',
             supporting_artifacts=['reports/ab_shared/novelty/NOVELTY_REVIEW.json'],
             not_supported_by=['A03/A04 outcomes do not prove novelty'], unit_of_analysis='Pinned direct prior', independence_warning='Versioned source scope only'),
        dict(claim='A02 native engineering qualification', status='SUPPORTED_ENGINEERING_SCOPE',
             supporting_artifacts=[artifacts['A02_ENGINEERING_ACCEPTANCE']], not_supported_by=['Scientific benefit and complete-prefix value'],
             unit_of_analysis='Eight engineering training roots', independence_warning='Engineering fixtures are excluded from scientific denominators'),
        dict(claim='A03 complete descriptive matrix and 23 rescues/1 loss', status='SUPPORTED_DESCRIPTIVE',
             supporting_artifacts=[artifacts['A03_COMPLETE_ANALYSIS']], not_supported_by=['Causal replacement effect and policy-family generalization'],
             unit_of_analysis='24 physical root clusters with two fixed heads and six arms', independence_warning='288 cells share roots and include shadow replication'),
        dict(claim='A04 local single-action paired labels', status='SUPPORTED_LOCAL_INTERVENTION_SCOPE',
             supporting_artifacts=[artifacts['A04_FINAL_CLOSEOUT']], not_supported_by=['Complete-prefix value and repeated learned deployment benefit'],
             unit_of_analysis='16 roots, 32 scheduled cuts, 30 known pairs', independence_warning='Four non-ties cover three roots, two negatives share one root'),
        dict(claim='A04 held-out predictive gate improvement', status='INCONCLUSIVE_CLOSED_AT_THIS_VERSION',
             supporting_artifacts=[artifacts['A04_FINAL_CLOSEOUT']], not_supported_by=['Optimizer completion'],
             unit_of_analysis='Root-grouped fit and validation cuts under two seeds', independence_warning='Same labels and split are shared by both model seeds'),
        dict(claim='A05/A06/A07 admitted at this version', status='CLOSED',
             supporting_artifacts=[artifacts['A04_FINAL_CLOSEOUT']], not_supported_by=['A01 candidate or A02 engineering qualification'],
             unit_of_analysis='Conditional research route', independence_warning='No new independent validation or second task has been established'),
    ]
    write_json(output/'CLAIM_MATRIX.json', dict(schema='ab-a-next-claim-lock-v1', claims=claims))
    costs = dict(a03_formal_controls=sum(row['result']['counts']['counts']['controls'] for row in accepted_shards),
        a03_formal_active_seconds=sum(row['result']['active_seconds'] for row in accepted_shards),
        a04_formal_counts=result['counts']['counts'], a04_formal_active_seconds=result['active_seconds'],
        a02_engineering_cumulative_controls=a02['result']['counts']['counts']['controls'],
        scope='Formal A03/A04 costs plus A02 cumulative engineering pointer. Historical failed engineering attempts remain under their original receipts.')
    write_json(output/'VERIFICATION.json', dict(schema='ab-a-next-evidence-lock-verification-v1',
        status='EVIDENCE_LOCKED', observed_utc=timestamp, input_count=len(entries), versions=versions,
        a03_statuses=dict(outcomes), a04_labels={str(key): labels[key] for key in (-1, 0, 1, None)}, costs=costs,
        exact_immutable_archive_count=len(archives), all_full_byte_receipts_reconciled=True,
        new_native_calls=0, new_policy_queries=0, new_optimizer_updates=0, new_cloud_jobs=0,
        scientific_execution_enabled=False, state_progression=['PLANNED', 'EVIDENCE_LOCKED']))
    (output/'CURRENT_STATUS.md').write_text(
        '# AB-A evidence lock\n\n'
        f'Observed {timestamp}. State EVIDENCE_LOCKED under the AB11.12 planning scope.\n\n'
        'A01 is DISTINCT_TESTABLE_CANDIDATE. A02 preserves its qualified engineering scope. '
        'A03 completed 288/288 cells with 95 SUCCESS, 181 VALID_POLICY_FAILURE, 12 INVALID_INITIAL and zero UNKNOWN/NOT_RUN. '
        'The two fixed heads share 24 physical root clusters. H6/H1 has 23 rescues and one reverse loss.\n\n'
        'A04 scheduled 32 slots with 26 ties, two CONTINUE-positive, two REPLACE-positive and two parent-success missing cuts. '
        'Both seed validation MSE values exceed the zero predictor and paired gain is zero. '
        'A04_INCONCLUSIVE_CLOSED_AT_THIS_VERSION remains the final disposition. A05/A06/A07 are closed at this version.\n\n'
        'All six A03/A04 archive manifests and persisted full-byte readback receipts reconcile. '
        'The accepted source runs are terminal. The next permitted work is direct-prior review and outcome-independent static mechanism audit. '
        'Raw journals remain in cloud archives. The earlier selected discordance audits carry outcome-based selection and are post-hoc case evidence.\n', encoding='utf8')
    (output/'NAMESPACE_BOUNDARY.md').write_text(
        '# Namespace and execution scope\n\n'
        'AB-A next follows the AB11.12 A0/A1/A2 planning stages. Legacy A00-A07 run identities and their accepted bytes remain historical evidence. '
        'The new namespace is distinct from ALT-A/ALT-B, AB-B, ACT and N9.\n\n'
        'Current operations are explicit-file reads, SHA-256, compact CPU analysis and proposal documents. '
        'The foundation policies remain frozen. New scientific execution requires a new contract and the execution boundary specified by AB_A_EXECUTOR_PLAN.md section 0. '
        'Existing user authorization for private checkpoint backup remains recorded in the project OPS configuration.\n', encoding='utf8')
    return dict(status='EVIDENCE_LOCKED', input_count=len(entries), archive_count=len(archives), output=str(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(lock(args.project_root.resolve(), Path.cwd()), separators=(',', ':')))
