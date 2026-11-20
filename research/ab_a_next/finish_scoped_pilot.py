"""Retain compact accepted shard results after cloud journal and full-byte audit."""

import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path

import operate_cloud_audit as audit
import operate_a1_archive as archive


def configure(number):
    if type(number) is not int or not 1<=number<=8:
        raise ValueError('One predeclared scientific shard required')
    audit.configure(audit.TASK/f'plans/20261112_ab_a_next/scoped_pilot_s{number:02d}_dispatch002')
    archive.FOLDER=audit.FOLDER/'ci_publisher'


def finish(number):
    configure(number)
    accepted=audit.read(archive.FOLDER/'ACCEPTANCE.json')
    readback=audit.read(audit.FOLDER/'READBACK.json')
    result=audit.read(audit.FOLDER/'THROUGHPUT_RESULT.json')
    receipt=accepted['receipt']; uploaded=receipt['uploaded']; source=receipt['archive']
    if (receipt['status']!='FULL_BYTE_SHA256_PASS' or uploaded['provider_readback']!='FULL_BYTE_SHA256_PASS'
            or receipt['run_id']!=audit.RUN or result['run_id']!=audit.RUN
            or source!=readback['archive'] or accepted['temporary_secret_removed'] is not True):
        raise ValueError('Exact full-byte cloud archive acceptance required')
    publisher,_,_=archive.modules()
    os.environ.setdefault('AB_A_DRIVE_PROXY','http://127.0.0.1:1089')
    drive=publisher.drive_session()
    with drive.request('GET','https://www.googleapis.com/drive/v3/files/'+uploaded['file_id'],
                       params={'fields':'id,name,size,trashed,parents,appProperties'}) as response:
        metadata=response.json()
    if (metadata['id']!=uploaded['file_id'] or metadata['name']!=source['name']
        or int(metadata['size'])!=source['bytes'] or metadata['trashed']
        or metadata['appProperties']['sha256']!=source['sha256']
        or metadata['appProperties']['run_id']!=audit.RUN
        or audit.proposal()['durable_destination']['folder_id'] not in metadata['parents']):
        raise ValueError('Independent Drive object identity differs')
    secrets=json.loads(archive.command('gh','secret','list','--repo',archive.REPO,'--json','name'))
    attempt=audit.read(archive.FOLDER/'TRANSFER_ATTEMPT.json')
    if any(r['name']==attempt['secret'] for r in secrets):
        raise ValueError('Temporary transaction credential remains')
    report=audit.TASK/f'reports/ab_a_next/scoped_pilot_s{number:02d}'
    if (report/'VERIFICATION.json').exists():
        return audit.read(report/'VERIFICATION.json')
    report.mkdir(parents=True,exist_ok=True)
    for original in (audit.FOLDER/'READBACK.json',audit.FOLDER/'THROUGHPUT_RESULT.json',
                     archive.FOLDER/'ACCEPTANCE.json'):
        body=original.read_bytes(); target=report/original.name
        if target.exists() and target.read_bytes()!=body:
            raise ValueError('Immutable compact science evidence changed')
        if not target.exists():
            target.write_bytes(body)
    complete=result['status']=='SCOPED_SCIENTIFIC_SHARD_COMPUTED'
    verification=dict(status='SCOPED_SCIENTIFIC_SHARD_AND_DURABILITY_PASS' if complete else
                            'SCOPED_SCIENTIFIC_SHARD_PARTIAL_DURABLY_RETAINED',
        observed_utc=datetime.now(timezone.utc).isoformat(),shard=number,run_id=audit.RUN,compute=readback['compute'],
        publisher=accepted['publisher'],durable=dict(name=source['name'],bytes=source['bytes'],sha256=source['sha256'],
            file_id=uploaded['file_id'],provider_readback='FULL_BYTE_SHA256_PASS'),
        independent_drive_metadata_match=True,temporary_secret_removed=True,
        host_compact_bytes=readback['host_download_bytes'],budget=result['budget'],
        scientific_plan_binding=result.get('scientific_plan_binding'),
        native_journal_audit=result.get('native_journal_audit'),
        automatic_replay=False,full_artifacts_downloaded_to_host=False,
        completed_scientific_work_must_not_replay=True)
    if complete and (verification['native_journal_audit']['physical_roots']!=4
                     or verification['budget']['pending'] is not None):
        raise ValueError('Complete scientific journal proof required')
    audit.write(report/'VERIFICATION.json',verification)
    return verification


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard',type=int,required=True)
    args=parser.parse_args()
    configure(args.shard)
    with audit.writer():
        result=finish(args.shard)
    print(json.dumps(dict(status=result['status'],run_id=result['run_id'],durable=result['durable']),allow_nan=False))
