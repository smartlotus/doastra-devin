"""Archive the exact completed A1 CPU process from Kaggle to Drive via cloud."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import operate_cloud_audit as audit


REPO = 'smartlotus/doastraforgpt'
FOLDER = audit.FOLDER/'ci_publisher'
BASE_PATH = audit.PROJECT/'.runtime/ab_a_native_env/research/ab_a/a02_ci_transfer.py'


def command(*arguments, data=None, env=None):
    value = subprocess.run(arguments,cwd=audit.TASK,input=data,capture_output=True,env=env,timeout=90)
    if value.returncode:
        raise RuntimeError('Cloud archive command failed; reconcile the recorded transaction')
    return value.stdout.decode('utf8').strip()


def modules():
    sys.path[:0]=[str(audit.PROJECT/'.runtime/ab_a_native_env/research/ab_a'),str(audit.PROJECT)]
    import operate_a02_ci_publish as publisher
    import importlib.util
    worker_path=audit.TASK/audit.proposal().get('transfer_worker','research/ab_a_next/a1_ci_transfer.py')
    module=importlib.util.spec_from_file_location('owned_cpu_archive_worker',worker_path)
    worker=importlib.util.module_from_spec(module);module.loader.exec_module(worker)
    base=worker.load_base(BASE_PATH)
    return publisher,worker,base


def bound():
    checked=audit.read(audit.FOLDER/'READBACK.json')
    compute=dict(checked['compute'],compact_names=['COMPUTE.json'],archive={key:checked['archive'][key] for key in ('name','bytes','sha256')})
    saved=audit.read(audit.FOLDER/'SAVE_RESPONSE.json')
    if compute['provider_status']!='COMPLETE' or compute['kernel_id']!=saved['kernelId'] or compute['version']!=1 or compute['run_id']!=audit.RUN:
        raise ValueError('Exact saved CPU version must be complete before archival')
    member,=[row for row in checked['archive']['files'] if row['name']=='COMPUTE.json']
    if audit.sha((audit.FOLDER/'COMPUTE.json').read_bytes())!=member['sha256']:
        raise ValueError('Compact compute differs from cloud manifest')
    return dict(run_id=audit.RUN,compute=compute,archive=checked['archive'],compact_results=[member],
                folder_id=audit.proposal()['durable_destination']['folder_id'])


def workflow():
    body = '''name: A-line CPU process cloud archive
on:
  push:
    branches:
      - 'codex/ab-a-next-transfer-*'
permissions:
  contents: read
concurrency:
  group: ab-a-next-archive-${{ github.ref }}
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
            ab_a_profile_base.py
            ab_a_transfer_base.py
          sparse-checkout-cone-mode: false
      - name: Transfer and full-byte verify accepted process archive
        env:
          AB_A_TRANSFER_SPEC: ${{ secrets[format('AB_A_TRANSFER_{0}', github.event.head_commit.message)] }}
        run: python3 -I -B cloud_worker.py
'''.encode()
    support_names = [pin['cloud_name'] for pin in audit.proposal().get('transfer_support_files', [])]
    extra = [name for name in support_names if name not in ('ab_a_profile_base.py','ab_a_transfer_base.py')]
    if len(extra) != len(set(extra)) or any(not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*\.py',name) for name in extra):
        raise ValueError('Cloud support paths must be distinct module filenames')
    anchor = b'            ab_a_transfer_base.py\n'
    if extra:
        if body.count(anchor) != 1:
            raise ValueError('Expected exact publisher sparse checkout anchor')
        body = body.replace(anchor,anchor+''.join('            '+name+'\n' for name in extra).encode())
        from native_publisher_bootstrap import repaired_workflow
        body = repaired_workflow(body)
    return body


def overlay_commit(suffix):
    head=command('git','rev-parse','HEAD')
    worker=(audit.TASK/audit.proposal().get('transfer_worker','research/ab_a_next/a1_ci_transfer.py')).read_bytes()
    base=BASE_PATH.read_bytes()
    import a1_ci_transfer
    if audit.sha(base)!=a1_ci_transfer.BASE_SHA256:
        raise ValueError('Verified transfer base changed')
    files={'cloud_worker.py':worker,'ab_a_transfer_base.py':base,'.github/workflows/ab_a_next_transfer.yml':workflow()}
    for pin in audit.proposal().get('transfer_support_files',[]):
        body=(audit.TASK/pin['path']).read_bytes()
        if audit.sha(body)!=pin['sha256'] or len(body)!=pin['bytes']:raise ValueError('Cloud transfer support source differs')
        files[pin['cloud_name']]=body
    with tempfile.TemporaryDirectory(prefix='overlay_index_',dir=FOLDER) as directory:
        env=dict(os.environ,GIT_INDEX_FILE=str(Path(directory)/'index'))
        command('git','read-tree',head,env=env)
        for name,body in files.items():
            oid=command('git','hash-object','-w','--stdin',data=body)
            command('git','update-index','--add','--cacheinfo','100644,'+oid+','+name,env=env)
        tree=command('git','write-tree',env=env)
    commit=command('git','commit-tree',tree,'-p',head,'-m',suffix)
    return commit,dict(base_commit=head,files=[dict(name=name,bytes=len(body),sha256=audit.sha(body)) for name,body in files.items()])


def dispatch():
    publisher,worker,base=modules()
    audit.guard()
    if (FOLDER/'TRANSFER_ATTEMPT.json').exists():
        raise FileExistsError('Reconcile this same Drive ID/session instead of dispatching again')
    data=bound()
    if command('gh','repo','view',REPO,'--json','isPrivate','--jq','.isPrivate')!='true':
        raise ValueError('Existing private repository required')
    location=audit.read(audit.FOLDER/'ARCHIVE_LOCATION.private.json')
    if location['archive']!=data['archive'] or location['identity']!={key:value for key,value in data['compute'].items() if key not in ('compact_names','archive')}:
        raise ValueError('Original Kaggle archive location binding differs')
    # Profile validation precedes any new Drive object or session allocation.
    sample=dict(source_url=location['url'],upload_url='https://www.googleapis.com/upload/drive/v3/files?upload_id=preflight',
        drive_access_token='preflight_credential_for_profile_only',drive_expiry_epoch=time.time()+3600,
        archive=data['archive'],folder_id=data['folder_id'],drive_file_id='preflight_0000000000',
        run_id=audit.RUN,prep=data['compute'],compact_results=data['compact_results'])
    worker.parse_spec(json.dumps(sample),base)
    os.environ.setdefault('AB_A_DRIVE_PROXY','http://127.0.0.1:1088')
    drive=publisher.drive_session();endpoint='https://www.googleapis.com/drive/v3/files'
    with drive.request('GET',endpoint+'/'+data['folder_id'],params={'fields':'id,trashed,capabilities(canAddChildren)'}) as response:
        meta=response.json()
    if meta['id']!=data['folder_id'] or meta['trashed'] or not meta['capabilities']['canAddChildren']:
        raise ValueError('Existing Drive destination unavailable')
    with drive.request('GET',endpoint,params={'fields':'files(id),nextPageToken','q':
        "'%s' in parents and trashed=false and (name='%s' or appProperties has { key='run_id' and value='%s' })"%(data['folder_id'],data['archive']['name'],audit.RUN)}) as response:
        prior=response.json()
    if prior.get('files') or prior.get('nextPageToken'):
        raise FileExistsError('Existing same-run Drive object: reconcile without new allocation')
    suffix='A1_'+str(time.time_ns());branch='codex/ab-a-next-transfer-'+suffix.lower();secret='AB_A_TRANSFER_'+suffix
    commit,source_manifest=overlay_commit(suffix)
    with drive.request('GET',endpoint+'/generateIds',params={'count':1,'space':'drive'}) as response:
        file_id,=response.json()['ids']
    attempt=dict(data,drive_file_id=file_id,branch=branch,head=commit,secret=secret,
        source_manifest=source_manifest,automatic_replay=False,local_archive_download=False,
        authority=audit.read(audit.AUTH)['id'],recorded_utc=datetime.now(timezone.utc).isoformat())
    audit.write(FOLDER/'TRANSFER_ATTEMPT.json',attempt)
    with drive.request('POST','https://www.googleapis.com/upload/drive/v3/files',
        params={'uploadType':'resumable','fields':'id'},headers={'X-Upload-Content-Length':str(data['archive']['bytes']),'X-Upload-Content-Type':'application/gzip'},
        json={'id':file_id,'name':data['archive']['name'],'parents':[data['folder_id']],
              'appProperties':{'doastra_line':'ab_a','run_id':audit.RUN,'sha256':data['archive']['sha256']}}) as response:
        upload=response.headers['Location']
    spec=dict(sample,upload_url=upload,drive_file_id=file_id,drive_access_token=drive.access_token,drive_expiry_epoch=drive.expiry)
    raw=json.dumps(spec);worker.parse_spec(raw,base)
    with (FOLDER/'TRANSFER_SESSION.dpapi').open('xb') as stream:
        stream.write(publisher.protect(raw.encode()))
    audit.guard()
    command('gh','secret','set',secret,'--repo',REPO,data=raw.encode())
    command('git','-c','gc.auto=0','push','origin',commit+':refs/heads/'+branch)
    if command('git','ls-remote','origin','refs/heads/'+branch).split()[0]!=commit:
        raise ValueError('Cloud transaction branch remote SHA differs')
    audit.write(FOLDER/'TRANSFER_PUSHED.json',dict(head=commit,branch=branch))
    return dict(status='CLOUD_TRANSFER_DISPATCHED',run_id=audit.RUN,head=commit,branch=branch,drive_file_id=file_id,local_archive_download=False)


def observe():
    publisher,worker,base=modules()
    attempt=audit.read(FOLDER/'TRANSFER_ATTEMPT.json');data=bound()
    if attempt['compute']!=data['compute'] or attempt['archive']!=data['archive']:
        raise ValueError('Original transfer binding changed')
    rows=json.loads(command('gh','run','list','--repo',REPO,'--branch',attempt['branch'],'--commit',attempt['head'],'--limit','4',
        '--json','databaseId,status,conclusion,headSha,headBranch,event'))
    if not rows:return dict(status='CLOUD_TRANSFER_EVENT_PENDING',run_id=audit.RUN)
    run,=rows
    if (run['headSha'],run['headBranch'],run['event'])!=(attempt['head'],attempt['branch'],'push'):
        raise ValueError('Cloud publisher identity differs')
    if run['status']!='completed':return dict(status=run['status'],github_run=run['databaseId'])
    secrets=json.loads(command('gh','secret','list','--repo',REPO,'--json','name'))
    if any(row['name']==attempt['secret'] for row in secrets):command('gh','secret','delete',attempt['secret'],'--repo',REPO)
    if run['conclusion']!='success':return dict(status='RECONCILE_SAME_DRIVE_OBJECT',github_run=run['databaseId'],drive_file_id=attempt['drive_file_id'])
    jobs=json.loads(command('gh','run','view',str(run['databaseId']),'--repo',REPO,'--json','jobs'))['jobs']
    job,=[row for row in jobs if row['name']=='transfer' and row['conclusion']=='success']
    log=command('gh','api','--allow-escape-sequences',f"repos/{REPO}/actions/jobs/{job['databaseId']}/logs")
    matches=re.findall(r'AB_A_TRANSFER_RECEIPT (\{[^\r\n]*\})',log)
    if len(matches)!=1:raise ValueError('Exact full-byte transfer receipt missing')
    receipt=json.loads(matches[0])
    if (receipt['status']!='FULL_BYTE_SHA256_PASS' or receipt['run_id']!=audit.RUN or receipt['compute']!=data['compute']
        or receipt['archive']!=data['archive'] or receipt['compact_results']!=data['compact_results']
        or receipt['uploaded']['file_id']!=attempt['drive_file_id'] or receipt['uploaded']['provider_readback']!='FULL_BYTE_SHA256_PASS'
        or receipt['automatic_replay'] is not False):
        raise ValueError('Full-byte receipt differs from expected object and process')
    audit.write(FOLDER/'AB_A_DRIVE_RECEIPT.json',receipt)
    result=dict(status='CPU_AUDIT_DURABLE_ARCHIVE_ACCEPTED',run_id=audit.RUN,receipt=receipt,
        publisher=dict(github_run=run['databaseId'],head=attempt['head'],branch=attempt['branch']),
        audit_compute=audit.read(audit.FOLDER/'AUDIT_COMPUTE_RECEIPT.json'),scientific_acceptance=False,
        automatic_replay=False,local_archive_download=False,temporary_secret_removed=True)
    audit.write(FOLDER/'ACCEPTANCE.json',result)
    return dict(status=result['status'],github_run=run['databaseId'],drive_file_id=attempt['drive_file_id'],
                archive_bytes=data['archive']['bytes'],archive_sha256=data['archive']['sha256'],audit_status=result['audit_compute']['status'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('dispatch','observe'))
    parser.add_argument('--proposal',type=Path)
    args=parser.parse_args()
    if args.proposal:
        audit.configure(args.proposal);FOLDER=audit.FOLDER/'ci_publisher'
    FOLDER.mkdir(parents=True,exist_ok=True)
    try:
        with audit.writer():result=(dispatch if args.operation=='dispatch' else observe)()
        print(json.dumps(result))
    except Exception as error:
        print(json.dumps(dict(status='RECONCILE_SAME_ARCHIVE',error_type=type(error).__name__,automatic_replay=False)))
        raise SystemExit(1) from None
