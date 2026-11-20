"""Explicit zero-VM T0 qualification after the Console owner says ready.

No login is started here. It requires a previously completed real login, runs a
separate refresh process, and preserves each attempt. No old result overwritten.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import signal
import subprocess
import sys
import uuid

import drive_transport as transport

HERE=Path(__file__).resolve().parent
INPUT_PATH='MyDrive/doastra_round2/mainline_pusht/environment/native_cp313_d9065e6c064cdcee.tar'
INPUT_BYTES=34088960
INPUT_SHA='6cf319965ab52bbeb48c49dd918c0f3e9496070478405921738956ec85057378'


def run(attempt):
    transport.identifier(attempt)
    output=HERE/'qualification'/attempt
    output.mkdir(parents=True,exist_ok=False)
    result=dict(schema='doastra.drive.t0.v1',status='T0_IN_PROGRESS',attempt=attempt,
        started_at_utc=datetime.now(timezone.utc).isoformat(),VM_allocations=0,
        source_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                       for name in ('drive_transport.py','controller_access.py','t0_qualify.py','Drive_Transport.ps1')},
        limitations=['No fresh-VM restoration','No model/native execution',
                     'No complete training restore','No unattended cloud self-release',
                     'Testing-mode refresh lifetime is limited; not permanent authorization'])
    def deadline(*unused):raise transport.TransportError('T0_WHOLE_COMMAND_DEADLINE')
    signal.signal(signal.SIGALRM,deadline);signal.setitimer(signal.ITIMER_REAL,300)
    try:
        if not (transport.PRIVATE/'token.json').exists():
            raise transport.TransportError('FIRST_REAL_LOGIN_REQUIRED_NO_AUTOMATIC_CONSENT')
        login=transport.read(transport.PRIVATE/'login.json')
        result['login_result']={'saved_real_login':True,
            'consent_mode_declared':login['consent_mode_declared'],
            'logged_in_at_utc':login['logged_in_at_utc']}
        process=subprocess.run([sys.executable,'-u','-B',str(HERE/'drive_transport.py'),
            '--max-seconds','120','status','--refresh'],capture_output=True,text=True,
            encoding='utf8',timeout=125)
        if process.returncode!=0:
            raise transport.TransportError('INDEPENDENT_PROCESS_REFRESH_OR_API_ACCESS_FAILED')
        refreshed=json.loads(process.stdout)
        if refreshed.get('status')!='DRIVE_API_ACCESS_OK':
            raise transport.TransportError('INDEPENDENT_REFRESH_RECEIPT_INVALID')
        result['independent_process_refresh_result']={'exit_code':process.returncode,
            'status':refreshed['status'],'separate_process':True}
        api=transport.DriveAPI(transport.LocalAuth());store=transport.Store(api)
        payload=json.dumps({'probe':'doastra-t0','attempt':attempt,'nonce':uuid.uuid4().hex},sort_keys=True).encode()
        if len(payload)>4096:raise transport.TransportError('T0_PROBE_EXCEEDS4KIB')
        probe=output/'probe.bin'
        with probe.open('xb') as stream:stream.write(payload)
        result['probe_receipt']=store.put(probe,'b1','t0-'+attempt,hashlib.sha256(payload).hexdigest(),4096)
        existing=api.resolve_path(INPUT_PATH,INPUT_SHA,INPUT_BYTES)
        observed=api.verify_bytes(existing['file_id'],INPUT_SHA,INPUT_BYTES)
        if observed!=INPUT_BYTES:raise transport.TransportError('EXISTING_INPUT_BYTE_COUNT_MISMATCH')
        existing.update(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',
                        content_verification_required=False,bytes=observed)
        result['existing_input_receipt']=existing
        folder=store.namespace('b1')
        manifest=dict(schema='doastra.drive.namespace.v1',line='b1',parent_id=folder,
            app_property_key='doastra_line',app_property_value='b1')
        path=output/'namespace-b1.json'
        with path.open('x',encoding='utf8') as stream:json.dump(manifest,stream,indent=2)
        result['namespace_manifest_path']=path.relative_to(transport.ROOT).as_posix()
        result['namespace_manifest_sha256']=transport.digest(path)['sha256']
        result['status']='T0_PASS'
    except Exception as error:
        result.update(status='T0_NOT_PASSED',error_type=type(error).__name__,
            reason=str(error) if type(error) is transport.TransportError else type(error).__name__)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        result['finished_at_utc']=datetime.now(timezone.utc).isoformat()
        transport.save(output/'T0_RESULT.json',result)
    print(json.dumps({'status':result['status'],'result_path':str(output/'T0_RESULT.json'),
                      'VM_allocations':0},ensure_ascii=True))
    return 0 if result['status']=='T0_PASS' else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',required=True)
    sys.exit(run(parser.parse_args().attempt))
