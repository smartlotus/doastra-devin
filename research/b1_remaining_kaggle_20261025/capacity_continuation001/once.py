"""Bounded, fail-closed one-shot capacity continuation; inspect is default.

No polling, controller edit, provider API, recovery ticket or retry loop.
An apply intent is permanently consumed even if cleanup/start fails.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess

from scripts.maintenance import b1_archive_cache_policy_campaign as cache
from scripts.maintenance.verified_hardlink_dedup import checked_path
from research.b1_remaining_kaggle_20261025 import campaign_capacity
from research.b1_remaining_kaggle_20261025.campaign import CONTRACT, PREFIX_RECEIPT
from research.b1_remaining_kaggle_20261025.segment_controller import (
    load, next_unit, _mutation_lock, STATUS_COMPLETE)
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha

ROOT, CAMPAIGN = cache.ROOT, cache.CAMPAIGN
OWN = Path(__file__).resolve().parent
JOURNAL = ROOT / '.runtime/b1_remaining_kaggle_20261025/capacity_continuation001'
WAIT = 'LOCAL_CAPACITY_WAIT_NO_SUBMISSION'


def write_new(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())


def native_processes():
    command = '[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new(); Get-CimInstance Win32_Process | Select-Object ProcessId,CommandLine,@{Name="created_epoch";Expression={([DateTimeOffset]$_.CreationDate).ToUnixTimeMilliseconds()/1000}} | ConvertTo-Json -Compress'
    result = subprocess.run(['powershell.exe', '-NoProfile', '-Command', command],
        check=True, capture_output=True, encoding='utf-8', timeout=30)
    rows = json.loads(result.stdout)
    if not isinstance(rows, list) or not rows:
        raise ValueError('Native CIM inventory unavailable')
    return rows


def owner_absent(host, rows):
    observed = datetime.now(timezone.utc).timestamp()

    def trusted_epoch(value):
        return type(value) in (int, float) and math.isfinite(value) and 0 < value <= observed + 1

    original_created = host.get('created_epoch')
    if type(host.get('pid')) is not int or host['pid'] <= 0 or not trusted_epoch(original_created):
        raise ValueError('Original native host identity required')
    for row in rows:
        if row['ProcessId'] == host['pid']:
            current_created = row.get('created_epoch')
            # CIM reports milliseconds; old launch receipts may retain sub-ms precision.
            # Require a distinctly later creation, not merely unequal float encoding.
            if not trusted_epoch(current_created) or current_created <= original_created + 0.01:
                raise ValueError('Original owner alive or PID creation identity untrusted')
            if not isinstance(row.get('CommandLine'), str) or not row['CommandLine'].strip():
                raise ValueError('Reused PID command identity unavailable')
        text = (row.get('CommandLine') or '').replace('\\', '/').lower()
        if row['ProcessId'] == os.getpid():
            continue
        if ('-m research.b1_remaining_kaggle_20261025.campaign ' in text
            or ('run.ps1' in text and 'b1-campaign-batch' in text)
            or '-m research.b1_remaining_kaggle_20261025.dataset_transport ' in text):
            raise ValueError('B1 host/campaign/transport still active')


def parse_capacity_log(text):
    decoder = json.JSONDecoder()
    value, end = decoder.raw_decode(text.lstrip('\ufeff \r\n\t'))
    tail = text.lstrip('\ufeff \r\n\t')[end:].strip()
    if tail and json.loads(tail) != {'exit_code': 0}:
        raise ValueError('Host exit trailer not successful')
    if value.get('status') != WAIT or value.get('next_unit_admissible') is not False:
        raise ValueError('Not a pure capacity exit')
    return value


def source_check():
    bindings = read(OWN / 'SOURCE_BINDING.json')
    for name, expected in bindings.items():
        if sha(checked_path(ROOT, ROOT / name)) != expected:
            raise ValueError('Reviewed source changed: ' + name)


def inspect(host_path, stdout_path, stderr_path, expected_controller_sha):
    source_check()
    controller = CAMPAIGN / 'controller.json'
    state = load(controller)
    if state['status'] == STATUS_COMPLETE and state['next_index'] == 44:
        return {'status': 'CAMPAIGN_COMPLETE_NO_ACTION'}
    if sha(controller) != expected_controller_sha:
        raise ValueError('Controller identity changed')
    index = state['next_index']
    if type(index) is not int or not 38 <= index <= 43:
        raise ValueError('Only remaining next38..43 admitted')
    if state['status'] != 'READY_FOR_NEXT_SEGMENT' or state['stop_requested'] is not False or (CAMPAIGN / 'STOP').exists():
        raise ValueError('STOP or non-ready state')
    if (CAMPAIGN / f'unit{index:03d}').exists():
        raise ValueError('Target unit directory exists; no preparation/submission replay')
    if any(row.get('index') == index for row in state['provider_operations']):
        raise ValueError('Target operation already exists')
    evidence_paths = []
    for p in (host_path, stdout_path, stderr_path):
        p = checked_path(ROOT, p)
        if not (p.is_relative_to(CAMPAIGN) or p.is_relative_to(JOURNAL)):
            raise ValueError('Evidence must belong to canonical campaign or this helper')
        evidence_paths.append(p)
    host_path, stdout_path, stderr_path = evidence_paths
    host = read(host_path)
    if host.get('entry') != 'scripts/run.ps1 b1-campaign-batch':
        raise ValueError('Original fixed host entry required')
    if stderr_path.read_text(encoding='utf-8-sig').strip():
        raise ValueError('Nonempty error log requires independent reconciliation')
    result = parse_capacity_log(stdout_path.read_text(encoding='utf-8-sig'))
    recorded = read(CAMPAIGN / 'LOCAL_CAPACITY.json')
    if recorded.get('index') != index or {k:v for k,v in recorded.items() if k not in ('index','observed_utc')} != result:
        raise ValueError('Capacity exit does not bind current recorded capacity')
    if datetime.fromisoformat(recorded['observed_utc']).timestamp() < host['created_epoch']:
        raise ValueError('Capacity evidence predates host')
    rows = native_processes()
    owner_absent(host, rows)
    unit = next_unit(controller, contract=read(CONTRACT), prefix=read(PREFIX_RECEIPT))
    if unit is None or result['unit_id'] != unit['id']:
        raise ValueError('Capacity unit differs from original schedule')
    predecessor = cache.binding(index - 1, require_archive=True)
    if result['headroom_bytes'] != campaign_capacity.HEADROOM_BYTES:
        raise ValueError('Original headroom required')
    return dict(status='VERIFIED_CAPACITY_EXIT', index=index, unit=unit,
        controller_sha256=expected_controller_sha, old_host=host,
        evidence_sha256={str(p.relative_to(ROOT)):sha(p) for p in (host_path, stdout_path, stderr_path, CAMPAIGN/'LOCAL_CAPACITY.json')},
        predecessor=predecessor)


def capacity(unit, index):
    reference = CAMPAIGN / 'unit001'
    accepted = read(reference / 'lifecycle/HOST_ACCEPTANCE.json')
    return campaign_capacity.check(CAMPAIGN, unit, reference_export=reference/'export',
        reference_archive=accepted['archive'], previous_export=CAMPAIGN/f'unit{index-1:03d}/export')


def reclaim(index, attempt, recheck, has_capacity):
    releases = []
    # Only the final seed's non-milestone generations can enter this helper.
    for candidate in range(34, index - 2):
        if has_capacity():
            break
        if candidate in cache.PRESERVED or not cache.eligible(candidate, index):
            continue
        aliases = cache.paths_for(candidate)
        if not any((ROOT / name).exists() for name in aliases):
            continue
        recheck()
        audit = cache.audit(candidate)  # Includes full archive hash/member proof and alias checks.
        write_new(attempt / f'AUDIT{candidate:03d}.json', audit)
        for name in audit['plan']['paths']:
            checked_path(cache.BASE, ROOT/name).resolve().relative_to(ROOT.resolve())
        small = {str(p.relative_to(ROOT)):sha(p) for j in (candidate,candidate+1)
            for p in (CAMPAIGN/f'unit{j:03d}').rglob('*.json') if p.stat().st_size < 1024**2}
        recheck()
        cache.record_map(candidate)
        result = cache.offline_readback(cache.policy(candidate),
            CAMPAIGN/f'unit{candidate:03d}/export/B1_PREDECESSOR_ACCEPTANCE.json',
            CAMPAIGN/f'unit{candidate+1:03d}/prepared/BINDING.json',
            CAMPAIGN/f'unit{candidate+1:03d}/predecessor_operation/READBACK.json', release_cache=True)
        write_new(attempt/f'RELEASE{candidate:03d}.json', result)
        if result['release']['total_released_raw_bytes'] != audit['physical_reclaim_bytes']:
            raise ValueError('Released allocation total differs from audit')
        if any(sha(ROOT/p) != h for p,h in small.items()):
            raise ValueError('Historical small JSON changed')
        if sha(ROOT/audit['plan']['archive']) != audit['plan']['archive_sha256']:
            raise ValueError('Retained archive changed')
        if any((ROOT/name).exists() for name in audit['plan']['paths']):
            raise ValueError('Alias release incomplete')
        releases.append(dict(index=candidate, bytes=result['release']['total_released_raw_bytes']))
    return releases


def start_original(attempt):
    # Durable intent must exist before this function; never retry an ambiguous spawn.
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    command = ['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',
               str(ROOT/'scripts/run.ps1'),'b1-campaign-batch']
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    with (attempt/'host.stdout.log').open('xb') as out, (attempt/'host.stderr.log').open('xb') as err:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=out, stderr=err, startupinfo=startup,
            creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
    rows = [row for row in native_processes() if row['ProcessId'] == process.pid]
    if len(rows) != 1 or not isinstance(rows[0].get('created_epoch'), (int,float)):
        raise ValueError('Spawn occurred but native identity not confirmed; do not retry')
    return dict(pid=process.pid, created_epoch=rows[0]['created_epoch'], entry='scripts/run.ps1 b1-campaign-batch',
                launch_observed_utc=datetime.now(timezone.utc).isoformat(),
                status='HOST_STARTED_NOT_PROVIDER_ACCEPTANCE')


def run(host, stdout, stderr, expected_sha, *, apply=False):
    def verify():
        return inspect(host, stdout, stderr, expected_sha)
    facts = verify()
    if facts['status'] == 'CAMPAIGN_COMPLETE_NO_ACTION' or not apply:
        return facts
    index = facts['index']
    # One durable attempt per index. Never remove or reuse an interrupted intent.
    attempt = JOURNAL / f'unit{index:03d}'
    JOURNAL.mkdir(parents=True, exist_ok=True)
    attempt.mkdir(exist_ok=False)
    write_new(attempt/'INTENT.json', facts)
    try:
        with _mutation_lock(CAMPAIGN/'controller.json'):
            verify()
            protected = {str(CAMPAIGN/f'unit{j:03d}/export/state.pt'):sha(CAMPAIGN/f'unit{j:03d}/export/state.pt')
                         for j in (32,33,index-1,index-2)}
            write_new(attempt/'PROTECTED.json', protected)
            enough = lambda: capacity(facts['unit'], index)['next_unit_admissible']
            releases = reclaim(index, attempt, verify, enough)
            measured = capacity(facts['unit'], index)
            write_new(attempt/'CAPACITY_AFTER.json', measured)
            if not measured['next_unit_admissible']:
                result = dict(status='INSUFFICIENT_CAPACITY_NO_START_NO_RETRY', releases=releases)
            else:
                verify()
                if any(sha(p) != h for p,h in protected.items()):
                    raise ValueError('Protected state changed')
                write_new(attempt/'START_INTENT.json', dict(index=index, controller_sha256=expected_sha))
                result = start_original(attempt)
                result['releases'] = releases
            write_new(attempt/'RESULT.json', result)
            return result
    except Exception as exc:
        write_new(attempt/'FAILURE.json', dict(status='STOPPED_NO_AUTOMATIC_RETRY', error_type=type(exc).__name__, error=str(exc)))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('host','stdout','stderr','expected-controller-sha'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--apply', action='store_true')
    a = p.parse_args()
    print(json.dumps(run(Path(a.host),Path(a.stdout),Path(a.stderr),a.expected_controller_sha,apply=a.apply),indent=2))


if __name__ == '__main__':
    main()
