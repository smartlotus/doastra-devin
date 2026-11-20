"""Finish the existing A2 stage after the eight-shard operator hands it off."""

import json
import msvcrt
import sys
import time

import operate_a1_archive as archive
import operate_cloud_audit as audit
from finish_scoped_analysis import finish
from prepare_scoped_analysis import FOLDER, prepare


REPORTS = audit.TASK/'reports/ab_a_next'
PAUSE = REPORTS/'PAUSE_AFTER_CURRENT_A2_001.json'


def say(status, **fields):
    print(json.dumps(dict(status=status, **fields),allow_nan=False), flush=True)


def handoff_ready():
    paths = [REPORTS/f'scoped_pilot_s{number:02d}/VERIFICATION.json' for number in range(1, 9)]
    return all(path.is_file() for path in paths)


def advance_analysis():
    sys.path.insert(0, str(audit.PROJECT))
    from research.kaggle_adapter_20261024.account import authenticated_api

    audit.configure(FOLDER)
    archive.FOLDER = audit.FOLDER/'ci_publisher'
    api = authenticated_api()
    deadline = time.monotonic()+2700
    previous = None
    read_errors = 0
    while time.monotonic()<deadline:
        audit.guard()
        if (archive.FOLDER/'ACCEPTANCE.json').is_file():
            return finish()
        phase = 'acquire_run_writer'
        try:
            with audit.writer():
                if (archive.FOLDER/'TRANSFER_ATTEMPT.json').is_file():
                    phase = 'publisher_observation'
                    value = archive.observe()
                    if value['status']=='RECONCILE_SAME_DRIVE_OBJECT':
                        raise RuntimeError('Reconcile the already recorded Drive ID')
                elif (audit.FOLDER/'READBACK.json').is_file():
                    phase = 'publisher_dispatch'
                    archive.FOLDER.mkdir(exist_ok=True)
                    value = archive.dispatch()
                elif (audit.FOLDER/'SAVE_RESPONSE.json').is_file():
                    phase = 'kaggle_observation'
                    value = audit.observe(api)
                elif (audit.FOLDER/'SAVE_ATTEMPT.json').is_file():
                    raise RuntimeError('Reconcile the recorded Save without another submission')
                else:
                    phase = 'kaggle_dispatch'
                    value = audit.launch(api)
            read_errors = 0
        except Exception as error:
            retry = type(error).__name__ in ('ConnectionError','Timeout','TimeoutExpired','ConnectTimeout','ReadTimeout','SSLError')
            if phase not in ('kaggle_observation','publisher_observation') or not retry or read_errors>=5:
                raise
            read_errors += 1
            say('RETRY_SAME_CLOSEOUT_OBSERVATION', phase=phase, attempt=read_errors,
                error_type=type(error).__name__)
            time.sleep(15)
            continue
        state = value.get('status',value.get('provider_status'))
        if state != previous:
            say(state, run_id=audit.RUN, kernel_id=value.get('kernel_id',value.get('compute',{}).get('kernel_id')))
            previous = state
        time.sleep(15)
    raise TimeoutError('Closeout observation window ended; reconcile same run')


def main():
    instruction = audit.read(PAUSE)
    if (instruction['status']!='USER_REQUESTED_PAUSE_AFTER_CURRENT_A2'
            or instruction['stop_before_A3'] is not True):
        raise ValueError('Exact current-stage pause instruction required')
    probe=audit.read(REPORTS/'scoped_analysis_probe_cpu_001/VERIFICATION.json')
    if probe['status']!='SCOPED_A2_ANALYSIS_INPUT_AND_DURABILITY_PASS':
        raise ValueError('Accepted cloud analysis input qualification required')
    family=audit.PROJECT/'.runtime/ab_a_cloud/ab_a_next_a2_scoped_pilot_20261116_family'
    with (family/'.closeout.writer.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        deadline=time.monotonic()+24*3600
        say('WAITING_FOR_EIGHT_ORIGINAL_SHARD_RECEIPTS',scientific_save_authorized=False)
        while not handoff_ready():
            audit.guard()
            if time.monotonic()>=deadline:
                say('CLOSEOUT_WAIT_BOUNDARY',automatic_replay=False)
                return
            time.sleep(20)
        final_receipt=REPORTS/'scoped_analysis_cpu_001/VERIFICATION.json'
        if final_receipt.is_file():
            result=audit.read(final_receipt)
        else:
            if not FOLDER.exists():
                say(**prepare())
            result=advance_analysis()
        say(result['status'],durable=result['durable'],next='Verify compact closeout, checkpoint and pause')


if __name__=='__main__':
    main()
