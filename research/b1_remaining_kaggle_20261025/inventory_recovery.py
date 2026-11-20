"""Root-only recovery of unit029's inventory preflight host failure; no provider calls."""
from pathlib import Path
from datetime import datetime, timezone
import psutil
from .prepared_recovery import verify
from .prepare_unit import ROOT
from .segment_controller import load, _mutation_lock
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha, digest, atomic

CANONICAL = ROOT/'.runtime/b1_remaining_kaggle_20261025/formal_batch001'
INDEX = 29
OLD_PIDS = (10852, 5760)
HOST_SHA = 'a3b30c8c105f06e59257bd14e767bbe2d1382212dbe67aabcb2633c7c727e946'


def quiescent(campaign):
    if any(psutil.pid_exists(pid) for pid in OLD_PIDS):
        raise ValueError('Original owners must be absent; PID reuse also refuses')
    for process in psutil.process_iter(['pid', 'cmdline']):
        try:
            args = process.info['cmdline'] or []
            text = ' '.join(args).replace('\\', '/').lower()
            if ('research.b1_remaining_kaggle_20261025.campaign' in args
                    or ('b1-campaign-batch' in text and 'run.ps1' in text)
                    or ('research.b1_remaining_kaggle_20261025.dataset_transport' in args
                        and str(campaign/'unit029').replace('\\','/').lower() in text)):
                raise ValueError('Campaign or unit029 transport owner is still active')
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except psutil.AccessDenied as exc:
            raise ValueError('Cannot establish process quiescence') from exc


def evidence(campaign, state):
    unit = campaign/'unit029'
    if (state['next_index'] != INDEX or state['status'] != 'READY_FOR_NEXT_SEGMENT'
            or state['stop_requested'] is not False or (campaign/'STOP').exists()):
        raise ValueError('Exact READY unit029 without STOP required')
    if sha(campaign/'HOST_RESUME011.json') != HOST_SHA:
        raise ValueError('Original host launch identity differs')
    progress = read(unit/'PROGRESS.json')
    error = campaign/'host.resume011.stderr.log'
    text = error.read_text(encoding='utf-8-sig')
    if (progress.get('stage') != 'predecessor-upload'
            or 'batch_bridge' not in text
            or 'batch_bridge failed:' not in text):
        raise ValueError('Original inventory preflight failure evidence required')
    # Never admit a submitted or ambiguous GPU operation, including partial lifecycle.
    if any((unit/name).exists() for name in ('lifecycle','SAVE_ATTEMPT.json','BATCH_PREFLIGHT.json','UNIT_RESULT.json','BUDGET_RESUME_SNAPSHOT.json')):
        raise ValueError('GPU lifecycle/attempt already exists; no replay')
    if any(row.get('index') == INDEX for row in state['provider_operations']):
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
    controller = campaign/'controller.json'; target = campaign/'unit029/PREPARED_RESUME.json'
    # Original exclusive controller mutation lock; never delete a pre-existing lock.
    with _mutation_lock(controller):
        state = load(controller)
        if target.exists():
            journal = read(target)
            if (journal.get('schema') != 'b1.inventory-preflight-resume.v1'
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
            journal = dict(schema='b1.inventory-preflight-resume.v1',
                reason='ORIGINAL_INVENTORY_PREFLIGHT_FAILED_BEFORE_SUBMISSION',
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
