"""One writer advances the eight already frozen shards without scientific replay."""

from datetime import datetime,timezone
import json
import msvcrt
import os
import sys
import time

import operate_cloud_audit as audit
import operate_a1_archive as archive
from finish_scoped_pilot import configure,finish


def main():
    sys.path.insert(0,str(audit.PROJECT))
    from research.kaggle_adapter_20261024.account import authenticated_api
    family=audit.PROJECT/'.runtime/ab_a_cloud/ab_a_next_a2_scoped_pilot_20261116_family'
    family.mkdir(exist_ok=True)
    started=time.monotonic(); previous=None
    with (family/'.family.writer.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        def emit(value):
            nonlocal previous
            state=json.dumps(value,sort_keys=True,allow_nan=False)
            if state!=previous:
                line=dict(observed_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**value)
                with (family/'EVENTS.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(line,allow_nan=False)+'\n')
                print(json.dumps(line,allow_nan=False),flush=True)
                previous=state
        for number in range(1,9):
            configure(number); audit.guard();audit.proposal()
            api=authenticated_api()
            read_failures=0
            for _ in range(1440):
                # This is an observation ceiling. Frozen scientific active and
                # provider-session caps remain in each original proposal.
                if time.monotonic()-started>=24*3600:
                    emit(dict(status='CONTROLLER_OBSERVATION_BOUNDARY',shard=number));return
                audit.guard()
                report=audit.TASK/f'reports/ab_a_next/scoped_pilot_s{number:02d}/VERIFICATION.json'
                if report.exists():
                    v=audit.read(report)
                    emit(dict(status=v['status'],shard=number,drive_file_id=v['durable']['file_id']))
                    if v['status']!='SCOPED_SCIENTIFIC_SHARD_AND_DURABILITY_PASS':
                        return
                    break
                phase='acquire_run_writer'
                try:
                    with audit.writer():
                        phase='accepted_receipt_read'
                        if (archive.FOLDER/'ACCEPTANCE.json').exists():
                            v=finish(number)
                            emit(dict(status=v['status'],shard=number,drive_file_id=v['durable']['file_id']))
                            if v['status']!='SCOPED_SCIENTIFIC_SHARD_AND_DURABILITY_PASS':return
                            break
                        if (archive.FOLDER/'TRANSFER_ATTEMPT.json').exists():
                            phase='publisher_observation'
                            value=archive.observe()
                            emit(dict(shard=number,**value))
                            if value['status']=='RECONCILE_SAME_DRIVE_OBJECT':return
                        elif (audit.FOLDER/'READBACK.json').exists():
                            phase='publisher_dispatch'
                            archive.FOLDER.mkdir(exist_ok=True)
                            value=archive.dispatch();emit(dict(shard=number,**value))
                        elif (audit.FOLDER/'SAVE_RESPONSE.json').exists():
                            phase='kaggle_observation'
                            value=audit.observe(api)
                            emit(dict(shard=number,status=value.get('status',value.get('provider_status')),
                                      kernel_id=value.get('kernel_id',value.get('compute',{}).get('kernel_id'))))
                        elif (audit.FOLDER/'SAVE_ATTEMPT.json').exists():
                            emit(dict(status='RECONCILE_RECORDED_SAVE_WITHOUT_REPLAY',shard=number));return
                        else:
                            phase='kaggle_dispatch'
                            value=audit.launch(api);emit(dict(shard=number,**value))
                            if value['status']=='RESOURCE_WAIT':return
                    read_failures=0
                except Exception as error:
                    error_type=type(error).__name__
                    lock_busy=phase=='acquire_run_writer' and isinstance(error,PermissionError) and error.errno==13
                    transient_read=(phase in ('kaggle_observation','publisher_observation','accepted_receipt_read')
                        and error_type in ('ConnectionError','Timeout','TimeoutExpired','ConnectTimeout','ReadTimeout','SSLError'))
                    if (lock_busy or transient_read) and read_failures<5:
                        read_failures+=1
                        emit(dict(status='RETRY_SAME_OBSERVATION',shard=number,phase=phase,
                                  attempt=read_failures,error_type=error_type))
                        time.sleep(15)
                        continue
                    emit(dict(status='RECONCILE_SAME_RUN_OR_TRANSFER',shard=number,error_type=type(error).__name__,
                              phase=phase,automatic_replay=False))
                    return
                time.sleep(15)
            else:
                emit(dict(status='SHARD_OBSERVATION_BOUNDARY',shard=number));return
        emit(dict(status='ALL_EIGHT_FROZEN_SHARDS_DURABLY_VERIFIED',automatic_replay=False))


if __name__=='__main__':
    main()
