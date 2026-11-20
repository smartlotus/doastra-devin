"""Read the accepted private qualification archive without local artifact staging."""
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import tarfile

import torch
from research.ab_b.bottleneck_cloud import training_state_matches


def proof(path):
    body = path.read_bytes()
    return dict(bytes=len(body), sha256=sha256(body).hexdigest())


def audit(project):
    task = Path(__file__).resolve().parents[3]
    runtime = project / '.runtime/ab_b_local_20261110/bottleneck_qualification_003'
    target = runtime / 'shard_01'
    spec = json.loads((runtime / 'CONTRACT_FROZEN.json').read_bytes())
    acceptance_path = target / 'ARCHIVE_ACCEPTANCE.json'
    accepted = json.loads(acceptance_path.read_bytes())
    compact_path = target / 'drive_relay/AB_B_B02A_RESULT.json'
    compact = json.loads(compact_path.read_bytes())
    assert accepted['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
    assert accepted['contract_id'] == compact['contract_id'] == spec['contract_id']
    assert accepted['compute']['kernel_id'] == 144504519 and accepted['compute']['version'] == 1
    assert accepted['compact_result'] == proof(compact_path)
    uploaded = accepted['uploaded']
    remote = 'gdrive:doastra-ab-b-20261110/' + uploaded['name']
    process = subprocess.run(['rclone', 'cat', remote], capture_output=True, timeout=120)
    body = process.stdout
    assert process.returncode == 0
    assert len(body) == uploaded['bytes'] == compact['archive']['bytes']
    assert sha256(body).hexdigest() == uploaded['sha256'] == compact['archive']['sha256']
    expected = {r['path']: r for r in compact['archive']['members']}
    members = {}
    with tarfile.open(fileobj=io.BytesIO(body), mode='r:') as archive:
        for entry in archive:
            assert entry.isfile() and entry.name in expected and entry.name not in members
            data = archive.extractfile(entry).read()
            assert dict(bytes=len(data), sha256=sha256(data).hexdigest()) == {
                k: expected[entry.name][k] for k in ('bytes', 'sha256')}
            members[entry.name] = data
    assert members.keys() == expected.keys()
    assert json.loads(members['TERMINAL.json']) == {k: v for k, v in compact.items() if k != 'archive'}
    ledger = json.loads(members['LEDGER.json'])
    assert ledger['counts'] == compact['counts'] == dict(
        controls=36, physics_steps=1800, teacher_queries=0, teacher_nfe=0,
        fte_queries=47, resets=3, optimizer_updates=12)
    assert ledger['pending'] is None and compact['pending'] is None and compact['failure'] is None
    q = compact['qualification']
    assert compact['status'] == q['status'] == 'BOTTLENECK_REAL_GPU_QUALIFICATION_PASS'
    assert q['zero_adapter_condition_bitwise'] and q['zero_adapter_actions_bitwise']
    assert q['training_resume_bitwise']
    payloads = {name: torch.load(io.BytesIO(data), map_location='cpu', weights_only=False)
                for name, data in members.items() if name.endswith('.pt')}
    full = [p for name, p in payloads.items() if name.startswith('continuous__') and p['step'] == 6]
    resumed = [p for name, p in payloads.items() if name.startswith('resumed__') and p['step'] == 6]
    assert len(full) == len(resumed) == 1 and training_state_matches(full[0], resumed[0])
    assert full[0]['presentations'] == 96
    assert full[0]['binding']['identity']['contract_id'] == spec['contract_id']
    first_three = [p for name, p in payloads.items() if name.startswith('continuous__') and p['step'] == 3]
    split_three = [p for name, p in payloads.items() if name.startswith('resumed__') and p['step'] == 3]
    assert len(first_three) == 1 and len(split_three) == 2
    assert all(training_state_matches(first_three[0], p) for p in split_three)
    rows = q['native_timing']['rows']
    assert len(rows) == 3 and len({r['physical_root_sha256'] for r in rows}) == 1
    assert all(r['controls'] == 12 and r['queries'] == 2 and r['status'] == 'PREFIX_COMPLETE' for r in rows)
    old = json.loads((project / '.runtime/ops_ab_b_b02a/reports/ab_b/B02a/GRAPH_ACTIVE_BUDGET_002.json').read_bytes())
    # Full 120,000 controls, using the slower of the old full traces and all
    # three new arms' maximum measured control/query rates. No success discount.
    measured_evaluation = sum(40000 * (max(r['control_including_render_seconds']) +
        max(max(r['query_seconds']), max(q['all_arms'][r['arm']]['query_seconds'])) / 6) for r in rows)
    evaluation = max(old['B02b_120000_control_projection_seconds_at_observed_FTE_rate'], measured_evaluation)
    training = q['elapsed_seconds'] * 6000 / 12
    setup = compact['elapsed_seconds']
    offline_batches = 12 * ((945 + 15) // 16 + (223 + 15) // 16)
    offline_fit_and_host_copy_allowance = 180.0
    assert offline_fit_and_host_copy_allowance >= offline_batches * q['elapsed_seconds'] / 12
    shutdown_allowance = 120.0
    formal_cap = int(28800 - 1100 - compact['elapsed_seconds'] - shutdown_allowance)
    projection = evaluation + training + setup + offline_fit_and_host_copy_allowance
    result = dict(status='BOTTLENECK_QUALIFICATION_ARCHIVE_AUDITED',
        contract_id=spec['contract_id'], compact_result=proof(compact_path), acceptance=proof(acceptance_path),
        uploaded=uploaded, archive_members=len(members), checkpoint_payloads=len(payloads),
        continuous_resume_all_state_bitwise=True, engineering_counts=compact['counts'],
        qualification_actual_seconds=compact['elapsed_seconds'], prior_failed_lease_upper_seconds=1100,
        stage_cap_seconds=28800, shutdown_allowance_seconds=shutdown_allowance,
        formal_active_seconds_cap=formal_cap,
        formal_projection_seconds=projection, formal_projection_fits=projection <= formal_cap,
        projection=dict(full_120000_control_evaluation_seconds=evaluation,
            new_three_arm_control_max_projection_seconds=measured_evaluation,
            full_6000_updates_seconds=training, setup_and_extraction_seconds=setup,
            offline_fit_batches=offline_batches,
            offline_fit_and_host_copy_allowance_seconds=offline_fit_and_host_copy_allowance),
        projection_limits=['Timing is a conservative observed-rate projection, not a guarantee of future VM speed.',
            'Training estimate scales the entire 12-update qualification including its41 policy calls and checkpoint work.',
            'No episode horizon, update count, root or seed is reduced to fit; the hard active cap preserves any missing outcomes.'])
    output = task / 'reports/ab_b/B02b/QUALIFICATION_AUDIT_003.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    audit(Path('C:/Users/28389/Desktop/doastraforgpt'))
