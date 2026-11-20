"""Root-only recovery of unit036's inventory preflight host failure; no provider calls."""
from pathlib import Path
from datetime import datetime, timezone
import psutil
from .prepared_recovery import verify
from .prepare_unit import ROOT
from .segment_controller import load, _mutation_lock
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha, digest, atomic

CANONICAL = ROOT/'.runtime/b1_remaining_kaggle_20261025/formal_batch001'
INDEX = 36
OLD_PIDS = (49184, 27944)
FAILURE_SHA = '90ebd5994a084c746e6dae6c21386b26a4ddffa516966558984a0670c09aa4bb'
HOST_SHA = '060a5aa408f062c3680d4c7c07bb48a34f4727af234f7f97f5b26dfc9e7d6663'


def quiescent(campaign):
    import subprocess,json
    command = "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new(); Get-CimInstance Win32_Process | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    raw=subprocess.run(['powershell.exe','-NoProfile','-Command',command],capture_output=True,encoding='utf-8',check=True,timeout=30)
    processes=json.loads(raw.stdout)
    if not isinstance(processes,list) or not processes:raise ValueError('Native process inventory unavailable')
    if any(p['ProcessId'] in OLD_PIDS for p in processes):raise ValueError('Original owners must be absent; PID reuse refuses')
    for p in processes:
        text=(p.get('CommandLine') or '').replace('\\','/').lower()
        if (' -m research.b1_remaining_kaggle_20261025.campaign ' in text
            or ('b1-campaign-batch' in text and 'run.ps1' in text)
            or (' -m research.b1_remaining_kaggle_20261025.dataset_transport ' in text
                and str(campaign/'unit036').replace('\\','/').lower() in text)):
            raise ValueError('Campaign or exact transport owner still active')


def evidence(campaign, state):
    unit = campaign/'unit036'
    if (state['next_index'] != INDEX or state['status'] != 'READY_FOR_NEXT_SEGMENT'
            or state['stop_requested'] is not False or (campaign/'STOP').exists()):
        raise ValueError('Exact READY unit036 without STOP required')
    if sha(campaign/'HOST_RESUME014.json') != HOST_SHA:
        raise ValueError('Original host launch identity differs')
    progress = read(unit/'PROGRESS.json')
    error = campaign/'host.resume014.stderr.log'
    text = error.read_text(encoding='utf-8-sig')
    if sha(error) != FAILURE_SHA:raise ValueError('Exact original decode failure log required')
    if (progress.get('stage') != 'predecessor-upload'
            or 'batch_bridge' not in text
            or 'batch_bridge failed:' not in text or 'UnicodeDecodeError' not in text):
        raise ValueError('Original inventory preflight failure evidence required')
    # Never admit a submitted or ambiguous GPU operation, including partial lifecycle.
    if any((unit/name).exists() for name in ('lifecycle','DISPATCH_CONFIG.json','SAVE_ATTEMPT.json','BATCH_PREFLIGHT.json','UNIT_RESULT.json','BUDGET_RESUME_SNAPSHOT.json')):
        raise ValueError('GPU lifecycle/attempt already exists; no replay')
    if any(row.get('index') == INDEX or row.get('unit_id') == 'dose120_seed886103/step3000' for row in state['provider_operations']):
        raise ValueError('Provider operation already registered')
    quiescent(campaign)
    accepted = verify(campaign, INDEX)  # Original full prepared, predecessor and retained readback bytes.
    return dict(readback_sha256=digest(accepted),
                notebook_sha256=sha(unit/'prepared/notebook.ipynb'),
                progress_sha256=sha(unit/'PROGRESS.json'),
                failure_log_sha256=sha(error), host_launch_sha256=HOST_SHA,
                inventory_gate_sha256=sha(ROOT/'research/b1_remaining_kaggle_20261025/batch_bridge.py'))


def recover(campaign, expected_controller_sha):
    campaign = Path(campaign).resolve()
    if campaign != CANONICAL.resolve(): raise ValueError('Exact canonical campaign only')
    controller = campaign/'controller.json'; target = campaign/'unit036/PREPARED_RESUME.json'
    # Original exclusive controller mutation lock; never delete a pre-existing lock.
    with _mutation_lock(controller):
        state = load(controller)
        if target.exists():
            journal = read(target)
            if (journal.get('schema') != 'b1.preflight-exit-resume036.v1'
                    or journal.get('controller_sha256') != expected_controller_sha):
                raise ValueError('Existing recovery identity differs')
            original = journal['controller_snapshot']
            restored = dict(original, prepared_recovery_events=
                original.get('prepared_recovery_events', [])+[digest(journal)])
            if state == restored:
                evidence(campaign, state)
                return dict(status='ALREADY_REGISTERED_NO_REPLAY', next_index=INDEX)
            if state != original: raise ValueError('Controller changed after recovery intent')
        else:
            if sha(controller) != expected_controller_sha:
                raise ValueError('Controller SHA changed')
            facts = evidence(campaign, state)
            journal = dict(schema='b1.preflight-exit-resume036.v1',
                reason='ORIGINAL_BATCH_PREFLIGHT_EXIT_WITH_UTF8_DECODE_FAILURE_BEFORE_SUBMISSION',
                controller_snapshot=state, controller_sha256=expected_controller_sha,
                index=INDEX, owner_pids=list(OLD_PIDS), user_stop=False,
                provider_submitted=False, automatic_replay=False,
                authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
                observed_utc=datetime.now(timezone.utc).isoformat(), **facts)
            atomic(target, journal)
            restored = dict(state, prepared_recovery_events=
                state.get('prepared_recovery_events', [])+[digest(journal)])
        # A crash after exclusive journal creation is recoverable without another intent.
        facts = evidence(campaign, state)
        if any(journal.get(k) != v for k,v in facts.items()):
            raise ValueError('Recovery evidence changed')
        if load(controller) != state: raise ValueError('Controller changed under lock')
        atomic(controller, restored, replace=True)
    return dict(status='EXACT_PREPARATION_REGISTERED_NO_PROVIDER', next_index=INDEX,
                provider_submitted=False, next_entry='scripts/run.ps1 b1-campaign-batch')


def main():
    import argparse, json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',required=True)
    parser.add_argument('--expected-controller-sha',required=True)
    args=parser.parse_args()
    print(json.dumps(recover(args.campaign,args.expected_controller_sha)))


if __name__=='__main__':main()
