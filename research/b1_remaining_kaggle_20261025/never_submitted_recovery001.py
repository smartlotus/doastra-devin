"""Recover an unstopped, never-submitted preparation after its host has exited.

No fabricated internal STOP, provider call, budget reset or campaign source edit.
Root alone may invoke apply; check is read-only. Native PID+creation is required.
"""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import subprocess
from . import prepared_recovery
from .segment_controller import load, _mutation_lock
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha, digest, atomic

PINS = {
    'HOST_RESUME021.json': 'e77f0819956882c9f52fd2577f81e22ffb3ceee80931e8a410b90f51adc5371f',
    'HOST_RESUME022.json': 'a3a626b755b61c5bf07b0f87edb693a55db3877d1e75abec79b89a8513a5ab4d',
    'host.resume021.stderr.log': '12d10b8e4182d9fe877f10ff712ff181dcf4f4c6f25b070084bfbbfa1a6480e8',
    'host.resume022.stdout.log': '452a8b2fbacaa23d8d583deee42fa8e8490a083cdee65d4931869e418350a46e',
    'unit043/PROGRESS.json': '5b30f5175fe97eb78696fc79d0e367f80140dd2977cccdd6e5814332e9f92adc',
}


def native_snapshot():
    command = r'''$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $rows=@(Get-CimInstance Win32_Process | ForEach-Object { $created=$null; if ($_.CreationDate) { $created=([DateTimeOffset]$_.CreationDate).ToUnixTimeMilliseconds()/1000.0 }; [pscustomobject]@{pid=[int]$_.ProcessId;created_epoch=$created;name=$_.Name;command_line=$_.CommandLine} }); ConvertTo-Json -InputObject $rows -Compress'''
    result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
                            capture_output=True, text=True, encoding='utf-8', timeout=30, check=True)
    rows = json.loads(result.stdout)
    if not isinstance(rows, list):
        raise ValueError('Native complete process snapshot required')
    return rows


def exited(records, rows, campaign):
    checks = []
    for record in records:
        pid, created = record['pid'], record['created_epoch']
        if type(pid) is not int or pid <= 0 or type(created) not in (int, float) or not math.isfinite(created) or created <= 0:
            raise ValueError('Native recorded PID and creation epoch required')
        matches = [row for row in rows if row['pid'] == pid]
        if len(matches) > 1:
            raise ValueError('Ambiguous native PID snapshot')
        if matches and type(matches[0].get('created_epoch')) not in (int, float):
            raise ValueError('Current owner creation identity unavailable')
        if matches and abs(matches[0]['created_epoch'] - created) < 0.01:
            raise ValueError('Original native owner remains live')
        checks.append(dict(pid=pid, recorded_created_epoch=created,
            status='PID_REUSED_DIFFERENT_CREATION' if matches else 'PID_ABSENT',
            current_created_epoch=matches[0]['created_epoch'] if matches else None))
    for row in rows:
        command = row.get('command_line') or ''
        name = (row.get('name') or '').lower()
        python_writer = 'python' in name and re.search(r'-m\s+["\x27]?research\.b1_remaining_kaggle_20261025\.campaign(?:\s|["\x27]|$)', command)
        shell_writer = name in ('powershell.exe', 'pwsh.exe') and re.search(r'-File\s+.*run\.ps1["\x27]?\s+b1-campaign-batch(?:\s|$)', command, re.I)
        exact_transport = ('python' in name and re.search(
            r'-m\s+["\x27]?research\.b1_remaining_kaggle_20261025\.dataset_transport(?:\s|["\x27]|$)', command)
            and str(Path(campaign) / 'unit043').replace('\\', '/').lower()
                in command.replace('\\', '/').lower())
        if python_writer or shell_writer or exact_transport:
            raise ValueError('A B1 campaign writer is live')
    return checks


def inspect(campaign, expected_sha):
    campaign = Path(campaign).resolve()
    controller = campaign / 'controller.json'
    state = load(controller)
    index = state['next_index']
    unit = campaign / f'unit{index:03d}'
    if (sha(controller) != expected_sha or state['stop_requested'] is not False
            or state['status'] != 'READY_FOR_NEXT_SEGMENT' or state['budget'] != 105600
            or state['automatic_replay'] is not False or (campaign / 'STOP').exists()
            or index != 43 or any((unit / name).exists() for name in
                ('lifecycle', 'DISPATCH_CONFIG.json', 'SAVE_ATTEMPT.json', 'BATCH_PREFLIGHT.json',
                 'UNIT_RESULT.json', 'BUDGET_RESUME_SNAPSHOT.json'))):
        raise ValueError('Exact unstopped never-submitted controller required')
    if any(sha(campaign / name) != pin for name, pin in PINS.items()):
        raise ValueError('Original unit043 host failure/progress evidence differs')
    if read(unit / 'PROGRESS.json').get('stage') != 'predecessor-upload':
        raise ValueError('Original predecessor preparation stage required')
    # Include every root host receipt tied to this exact controller/predecessor,
    # including a later no-op recovery host; caller cannot omit a known owner.
    paths = sorted(campaign.glob('HOST_RESUME*.json'))
    if len(paths) > 100:
        raise ValueError('Host receipt inventory exceeds bound')
    records, sources = [], {}
    for path in paths:
        if not re.fullmatch(r'HOST_RESUME[0-9]+\.json', path.name):
            continue
        row = read(path)
        if row.get('controller_sha256') != expected_sha:
            continue
        if row.get('entry') != 'scripts/run.ps1 b1-campaign-batch' or row.get('accepted_predecessor') != index - 1:
            raise ValueError('Root owner receipt differs from original campaign entry')
        records.append(row)
        sources[path.name] = sha(path)
    if set(sources) != {'HOST_RESUME021.json', 'HOST_RESUME022.json'}:
        raise ValueError('Original native root host receipt required')
    ownership = exited(records, native_snapshot(), campaign)
    evidence = prepared_recovery.verify(campaign, index)
    return dict(state=state, index=index, owner_receipts=sources, ownership=ownership,
        failure_evidence=dict(PINS), readback_sha256=digest(evidence), notebook_sha256=sha(unit / 'prepared/notebook.ipynb'))


def resume(campaign, expected_sha):
    campaign = Path(campaign).resolve()
    controller = campaign / 'controller.json'
    before = inspect(campaign, expected_sha)
    with _mutation_lock(controller):
        # Repeat native ownership, original complete predecessor verification and
        # receipt inventory under the original controller transaction lock.
        checked = inspect(campaign, expected_sha)
        if any(checked[k] != before[k] for k in ('state', 'index', 'owner_receipts', 'readback_sha256', 'notebook_sha256')):
            raise ValueError('Preparation/controller/owner evidence changed')
        unit = campaign / f"unit{checked['index']:03d}"
        journal = dict(schema='b1.prepared-never-submitted-resume.v1',
            original_state=checked['state'], original_controller_sha256=expected_sha,
            reason='HOST_EXITED_DURING_PREDECESSOR_PREPARATION_NO_PROVIDER_ATTEMPT',
            owner_receipts=checked['owner_receipts'], native_owner_checks=checked['ownership'],
            failure_evidence=checked['failure_evidence'],
            readback_sha256=checked['readback_sha256'], notebook_sha256=checked['notebook_sha256'],
            authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
            provider_submitted=False, stop_cleared=False,
            observed_utc=datetime.now(timezone.utc).isoformat())
        path = unit / 'PREPARED_RESUME.json'
        if path.exists():
            prior = read(path)
            if any(prior.get(k) != v for k, v in journal.items() if k not in ('observed_utc', 'native_owner_checks')):
                raise ValueError('Existing prepared recovery journal differs')
            journal = prior
        else:
            atomic(path, journal)
        state = checked['state']
        restored = dict(state, prepared_recovery_events=state.get('prepared_recovery_events', []) + [digest(journal)])
        atomic(controller, restored, replace=True)
    return restored


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'apply'))
    parser.add_argument('--campaign', required=True)
    parser.add_argument('--expected-controller-sha', required=True)
    args = parser.parse_args()
    canonical = prepared_recovery.ROOT / '.runtime/b1_remaining_kaggle_20261025/formal_batch001'
    if Path(args.campaign).resolve() != canonical.resolve():
        parser.error('Canonical original campaign required')
    value = inspect(canonical, args.expected_controller_sha) if args.action == 'check' else resume(canonical, args.expected_controller_sha)
    print(json.dumps(dict(status='VERIFIED_NOT_APPLIED' if args.action == 'check' else 'PREPARED_RESUME_RECORDED',
                         next_index=value['index'] if args.action == 'check' else value['next_index'],
                         provider_submitted=False, stop_cleared=False)))


if __name__ == '__main__':
    main()
