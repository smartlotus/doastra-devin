"""Publish and accept the same exact native archive;never rerun its computation."""
import argparse
import base64
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import zlib

import operate_native_qualification_003 as op
from native_publisher_bootstrap import repaired_workflow
import native_ci_transfer as worker
from native_artifact_validate import RESULT,indexed,validate_result

REPO='smartlotus/doastraforgpt'
FOLDER=op.FOLDER/'ci_publisher'
BASE_PATH=op.PROJECT/'.runtime/ab_a_native_env/research/ab_a/a02_ci_transfer.py'


def command(*arguments,data=None,env=None):
    result=subprocess.run(arguments,cwd=op.TASK,input=data,capture_output=True,env=env,timeout=90)
    if result.returncode:raise RuntimeError('Native archive command failed;reconcile original transaction')
    return result.stdout.decode('utf-8').strip()


def modules():
    sys.path[:0]=[str(op.PROJECT/'.runtime/ab_a_native_env/research/ab_a'),str(op.PROJECT)]
    import operate_a02_ci_publish as publisher
    return publisher,worker.load_base(BASE_PATH)


def bound():
    proposal,spec=op.prepared();readback=op.read(op.FOLDER/'READBACK.json');saved=op.read(op.FOLDER/'SAVE_RESPONSE.json')
    compute=readback['compute'];result=op.read(op.FOLDER/RESULT)
    if compute['run_id']!=op.RUN or compute['kernel_id']!=saved['kernelId'] or compute['version']!=1 or compute['provider_status']!='COMPLETE':
        raise ValueError('Exact completed native Save required')
    validate_result(result,spec);manifest=indexed(readback['archive'],op.RUN);pin=manifest[RESULT]
    if op.sha((op.FOLDER/RESULT).read_bytes())!=pin['sha256']:raise ValueError('Native compact result differs')
    compute=dict(compute,compact_names=[RESULT],archive={k:readback['archive'][k] for k in ('name','bytes','sha256')})
    return dict(run_id=op.RUN,compute=compute,archive=readback['archive'],compact_results=[pin],folder_id=op.DESTINATION,expected_spec=spec)


def accepted_status():
    path = op.FOLDER / 'NATIVE_ACCEPTANCE.json'
    if not path.exists():
        return None
    acceptance = op.read(path)
    data = bound()
    receipt = acceptance['receipt']
    original = op.read(FOLDER / 'TRANSFER_ATTEMPT.json')
    uploaded = receipt['uploaded']
    result = op.read(op.FOLDER / RESULT)
    full = validate_result(result, data['expected_spec'])
    qualified = (full and receipt['native_archive_audit']['status'] == 'NATIVE_ARCHIVE_EXECUTION_RECOMPUTED_PASS'
                 and receipt['native_archive_audit']['counts'] == result['cumulative_counts'])
    status = 'NATIVE_QUALIFICATION_ACCEPTED' if qualified else 'PARTIAL_NATIVE_ARCHIVE_DURABLE_NOT_QUALIFIED'
    if (acceptance['status'] != status or acceptance['native_qualified'] is not qualified or (full and not qualified)
            or acceptance['binding'] != data['expected_spec']['binding']
            or acceptance['automatic_replay'] is not False or receipt['automatic_replay'] is not False
            or receipt['status'] != 'FULL_BYTE_SHA256_PASS' or uploaded['provider_readback'] != 'FULL_BYTE_SHA256_PASS'
            or any(receipt[key] != data[key] for key in ('compute', 'archive', 'compact_results', 'folder_id', 'run_id'))
            or uploaded['file_id'] != original['drive_file_id']
            or any(uploaded[key] != data['archive'][key] for key in ('name', 'bytes', 'sha256'))):
        raise ValueError('Existing native acceptance no longer matches its original computation and archive')
    return dict(status=acceptance['status'], native_qualified=qualified,
                github_run=acceptance['publisher']['github_run'], drive_file_id=uploaded['file_id'],
                archive_bytes=uploaded['bytes'], archive_sha256=uploaded['sha256'], automatic_replay=False)


def workflow():
    return repaired_workflow(b'''name: A-line native process archive
on:
  push:
    branches:
      - 'codex/ab-a-next-native-transfer-*'
permissions:
  contents: read
concurrency:
  group: ab-a-next-native-archive-${{ github.ref }}
  cancel-in-progress: false
jobs:
  transfer:
    if: github.event.repository.private && github.run_attempt == 1
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683
        with:
          persist-credentials: false
          sparse-checkout: |
            cloud_worker.py
            native_artifact_validate.py
            native_qualification.py
            sequence_protocol.py
            ab_a_transfer_base.py
          sparse-checkout-cone-mode: false
      - name: Verify native evidence and full Drive bytes
        env:
          AB_A_TRANSFER_SPEC: ${{ secrets[format('AB_A_TRANSFER_{0}', github.event.head_commit.message)] }}
        run: python3 -I -B cloud_worker.py
''')


def overlay(suffix):
    head=command('git','rev-parse','HEAD')
    files={'cloud_worker.py':(op.TASK/'research/ab_a_next/native_ci_transfer.py').read_bytes(),
        'native_artifact_validate.py':(op.TASK/'research/ab_a_next/native_artifact_validate.py').read_bytes(),
        'native_qualification.py':(op.TASK/'research/ab_a_next/native_qualification.py').read_bytes(),
        'sequence_protocol.py':(op.TASK/'research/ab_a_next/sequence_protocol.py').read_bytes(),
        'ab_a_transfer_base.py':BASE_PATH.read_bytes(),'.github/workflows/ab_a_next_native_transfer.yml':workflow()}
    if op.sha(files['ab_a_transfer_base.py'])!=worker.BASE_SHA256:raise ValueError('Pinned transport differs')
    # Byte identity of validator/query comparator in Git is required before a
    # private publisher receives any credential. No unreviewed working draft.
    for name in ('native_ci_transfer.py','native_artifact_validate.py','native_qualification.py','sequence_protocol.py'):
        path='research/ab_a_next/'+name
        if subprocess.check_output(['git','show',head+':'+path],cwd=op.TASK)!=(op.TASK/path).read_bytes():
            raise ValueError('Native archive sources need a verified checkpoint first')
    with tempfile.TemporaryDirectory(prefix='native-overlay-index-',dir=FOLDER) as directory:
        env=dict(os.environ,GIT_INDEX_FILE=str(Path(directory)/'index'));command('git','read-tree',head,env=env)
        for name,body in files.items():
            oid=command('git','hash-object','-w','--stdin',data=body)
            command('git','update-index','--add','--cacheinfo','100644,'+oid+','+name,env=env)
        tree=command('git','write-tree',env=env)
    commit=command('git','commit-tree',tree,'-p',head,'-m',suffix)
    return commit,dict(base_commit=head,files=[dict(name=n,bytes=len(b),sha256=op.sha(b)) for n,b in files.items()])


def dispatch():
    complete = accepted_status()
    if complete is not None:
        return complete
    publisher,base=modules();op.guard();data=bound()
    if (FOLDER/'TRANSFER_ATTEMPT.json').exists():raise FileExistsError('Reconcile same object/session/commit;never allocate twice')
    if command('gh','repo','view',REPO,'--json','isPrivate','--jq','.isPrivate')!='true':raise ValueError('Existing private repository required')
    location=op.read(op.FOLDER/'ARCHIVE_LOCATION.private.json')
    if location['archive']!=data['archive'] or location['identity']!={k:v for k,v in data['compute'].items() if k not in ('compact_names','archive')}:
        raise ValueError('Original native cloud archive location differs')
    sample=dict(source_url=location['url'],upload_url='https://www.googleapis.com/upload/drive/v3/files?upload_id=preflight',
        drive_access_token='preflight_credential_for_profile_only',drive_expiry_epoch=time.time()+3600,
        archive=data['archive'],folder_id=data['folder_id'],drive_file_id='preflight_0000000000',run_id=op.RUN,
        prep=data['compute'],compact_results=data['compact_results'],expected_spec=data['expected_spec'])
    worker.parse_spec(json.dumps(sample),base);op.drive_destination()
    suffix='NATIVE_'+str(time.time_ns());branch='codex/ab-a-next-native-transfer-'+suffix.lower();secret='AB_A_TRANSFER_'+suffix
    commit,sources=overlay(suffix);drive=publisher.drive_session();endpoint='https://www.googleapis.com/drive/v3/files'
    with drive.request('GET',endpoint+'/generateIds',params={'count':1,'space':'drive'}) as response:file_id,=response.json()['ids']
    attempt=dict(data,drive_file_id=file_id,head=commit,branch=branch,secret=secret,source_manifest=sources,automatic_replay=False,
        local_archive_download=False,authority=op.read(op.AUTH)['id'],recorded_utc=op.now())
    op.write(FOLDER/'TRANSFER_ATTEMPT.json',attempt)
    with drive.request('POST','https://www.googleapis.com/upload/drive/v3/files',params={'uploadType':'resumable','fields':'id'},
        headers={'X-Upload-Content-Length':str(data['archive']['bytes']),'X-Upload-Content-Type':'application/gzip'},
        json={'id':file_id,'name':data['archive']['name'],'parents':[data['folder_id']],
            'appProperties':{'doastra_line':'ab_a','run_id':op.RUN,'sha256':data['archive']['sha256']}}) as response:upload=response.headers['Location']
    spec=dict(sample,upload_url=upload,drive_file_id=file_id,drive_access_token=drive.access_token,drive_expiry_epoch=drive.expiry)
    raw=json.dumps(spec,separators=(',',':'));worker.parse_spec(raw,base)
    encoded=base64.b64encode(zlib.compress(raw.encode(),9))
    with (FOLDER/'TRANSFER_SESSION.dpapi').open('xb') as stream:stream.write(publisher.protect(raw.encode()))
    if len(encoded)>60*1024:raise ValueError('Compressed native secret exceeds bound;reconcile the protected same session')
    op.guard();command('gh','secret','set',secret,'--repo',REPO,data=encoded)
    command('git','-c','gc.auto=0','push','origin',commit+':refs/heads/'+branch)
    if command('git','ls-remote','origin','refs/heads/'+branch).split()[0]!=commit:raise ValueError('Native transfer branch SHA differs')
    op.write(FOLDER/'TRANSFER_PUSHED.json',dict(head=commit,branch=branch))
    return dict(status='NATIVE_CLOUD_TRANSFER_DISPATCHED',run_id=op.RUN,head=commit,branch=branch,drive_file_id=file_id,local_archive_download=False)


def reconcile_push():
    complete = accepted_status()
    if complete is not None:
        return complete
    op.guard()
    attempt=op.read(FOLDER/'TRANSFER_ATTEMPT.json');remote=command('git','ls-remote','origin','refs/heads/'+attempt['branch'])
    if remote:
        if remote.split()[0]!=attempt['head']:raise ValueError('Original native transfer branch conflicts')
    else:
        secrets=json.loads(command('gh','secret','list','--repo',REPO,'--json','name'))
        if not any(r['name']==attempt['secret'] for r in secrets):raise RuntimeError('Original transfer credential absent;reconcile same session')
        # No session,object,secret orscientific run is re-created by this action.
        command('git','cat-file','-e',attempt['head']+'^{commit}')
        command('git','-c','gc.auto=0','push','origin',attempt['head']+':refs/heads/'+attempt['branch'])
    if command('git','ls-remote','origin','refs/heads/'+attempt['branch']).split()[0]!=attempt['head']:raise ValueError('Original transfer commit not confirmed')
    op.write(FOLDER/'TRANSFER_PUSHED.json',dict(head=attempt['head'],branch=attempt['branch']))
    return dict(status='SAME_NATIVE_TRANSFER_PUSH_RECONCILED',run_id=op.RUN,drive_file_id=attempt['drive_file_id'],automatic_replay=False)


def observe(*, attempt_file='TRANSFER_ATTEMPT.json', receipt_parser=None):
    if attempt_file == 'TRANSFER_ATTEMPT.json' and receipt_parser is None:
        complete = accepted_status()
        if complete is not None:
            return complete
    attempt=op.read(FOLDER/attempt_file);data=bound()
    if any(attempt[k]!=data[k] for k in ('compute','archive','expected_spec')):raise ValueError('Original transfer binding changed')
    rows=json.loads(command('gh','run','list','--repo',REPO,'--branch',attempt['branch'],'--commit',attempt['head'],
        '--limit','4','--json','databaseId,status,conclusion,headSha,headBranch,event'))
    if not rows:return dict(status='NATIVE_TRANSFER_EVENT_PENDING',run_id=op.RUN)
    run,=rows
    if (run['headSha'],run['headBranch'],run['event'])!=(attempt['head'],attempt['branch'],'push'):raise ValueError('Native publisher event differs')
    if run['status']!='completed':return dict(status=run['status'],github_run=run['databaseId'])
    secrets=json.loads(command('gh','secret','list','--repo',REPO,'--json','name'))
    if any(r['name']==attempt['secret'] for r in secrets):command('gh','secret','delete',attempt['secret'],'--repo',REPO)
    if run['conclusion']!='success':return dict(status='RECONCILE_SAME_NATIVE_DRIVE_OBJECT',github_run=run['databaseId'],drive_file_id=attempt['drive_file_id'])
    jobs=json.loads(command('gh','run','view',str(run['databaseId']),'--repo',REPO,'--json','jobs'))['jobs']
    job,=[r for r in jobs if r['name']=='transfer' and r['conclusion']=='success']
    log=command('gh','api','--allow-escape-sequences',f"repos/{REPO}/actions/jobs/{job['databaseId']}/logs")
    if receipt_parser is None:
        matches=re.findall(r'AB_A_TRANSFER_RECEIPT (\{[^\r\n]*\})',log)
        if len(matches)!=1:raise ValueError('Native full-byte transfer receipt missing')
        receipt=json.loads(matches[0])
    else:
        receipt=receipt_parser(log)
    if (receipt['status']!='FULL_BYTE_SHA256_PASS' or receipt['run_id']!=op.RUN or receipt['compute']!=data['compute']
        or receipt['archive']!=data['archive'] or receipt['compact_results']!=data['compact_results'] or receipt['folder_id']!=data['folder_id']
        or receipt['uploaded']['file_id']!=attempt['drive_file_id'] or receipt['uploaded']['provider_readback']!='FULL_BYTE_SHA256_PASS'
        or any(receipt['uploaded'][k]!=data['archive'][k] for k in ('name','bytes','sha256')) or receipt['automatic_replay'] is not False):
        raise ValueError('Native durable receipt object/bytes/compute differs')
    full=validate_result(op.read(op.FOLDER/RESULT),data['expected_spec'])
    audit=receipt['native_archive_audit']
    qualified=full and audit['status']=='NATIVE_ARCHIVE_EXECUTION_RECOMPUTED_PASS' and audit['counts']==op.read(op.FOLDER/RESULT)['cumulative_counts']
    if full and not qualified:raise ValueError('Complete native result lacks full execution archive audit')
    op.write(FOLDER/'AB_A_DRIVE_RECEIPT.json',receipt)
    acceptance=dict(status='NATIVE_QUALIFICATION_ACCEPTED' if qualified else 'PARTIAL_NATIVE_ARCHIVE_DURABLE_NOT_QUALIFIED',
        run_id=op.RUN,binding=data['expected_spec']['binding'],native_qualified=qualified,receipt=receipt,
        publisher=dict(github_run=run['databaseId'],head=attempt['head'],branch=attempt['branch']),
        automatic_replay=False,local_archive_download=False,temporary_secret_removed=True,scientific_method_accepted=False)
    op.write(FOLDER/'ACCEPTANCE.json',acceptance);op.write(op.FOLDER/'NATIVE_ACCEPTANCE.json',acceptance)
    return dict(status=acceptance['status'],native_qualified=qualified,github_run=run['databaseId'],drive_file_id=attempt['drive_file_id'],
        archive_bytes=data['archive']['bytes'],archive_sha256=data['archive']['sha256'],automatic_replay=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('operation',choices=('dispatch','observe','reconcile-push'))
    args=parser.parse_args();FOLDER.mkdir(parents=True,exist_ok=True)
    try:
        with op.writer():result={'dispatch':dispatch,'observe':observe,'reconcile-push':reconcile_push}[args.operation]()
        print(json.dumps(result))
    except Exception as error:
        print(json.dumps(dict(status='RECONCILE_SAME_NATIVE_ARCHIVE',error_type=type(error).__name__,automatic_replay=False)));raise SystemExit(1) from None
