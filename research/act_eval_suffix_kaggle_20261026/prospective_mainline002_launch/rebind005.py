"""Fresh unsubmitted context, reusing exact version1 inputs and unchanged host code."""
import argparse,ast,json,os,shutil,time,uuid
from pathlib import Path
from . import launch as m

def prepare(source,target):
    source=Path(source).resolve();target=Path(target).resolve();target.relative_to(m.ROOT)
    old=m.check(source)
    if (source/'save').exists():raise ValueError('Previous cloud attempt exists; no new context')
    frozen=m.read(source/'FROZEN.json')
    if m.sha(source/'notebook.ipynb')!=frozen['notebook_sha256']:raise ValueError('Original notebook changed')
    receipts={role:m.read(source/(role+'_publish')/'READBACK.json') for role in ('input','grant')}
    for role,receipt in receipts.items():
        if receipt['status']!='PRIVATE_VERSION1_FULL_BYTES_VERIFIED' or receipt['ref']!=m.role_ref(source,role)+'/1':raise ValueError('Original actual full readback required')
    target.mkdir(parents=True,exist_ok=False);nonce=str(uuid.uuid4())
    payload=m.read(source/'PAYLOAD_DRAFT.json');cfg=payload['config'];worker='/tmp/act_mainline_'+nonce.replace('-','')
    payload['home']='/tmp/act_mainline_launch_'+nonce.replace('-','');cfg['context']['notebook_uuid']=nonce
    cfg.update(cold=worker,worker_base=worker,provider_cap_evidence=worker+'/PROVIDER_CAP_EVIDENCE.json',scope_path=worker+'/PROSPECTIVE_SCOPE.json')
    m.save(target/'PAYLOAD_DRAFT.json',payload)
    (target/'input').mkdir()
    for name in old['input_files']:os.link(source/'input'/name,target/'input'/name)
    plan=dict(old,nonce=nonce,draft_sha256=m.sha(target/'PAYLOAD_DRAFT.json'))
    m.save(target/'PLAN.json',plan)
    m.save(target/'GRANT_IDENTITY.json',m.read(source/'GRANT_IDENTITY.json'))
    m.save(target/'REUSE.json',dict(schema='act-mainline-host-rebind005.v1',source=str(source),
        previous_plan_sha256=m.sha(source/'PLAN.json'),previous_frozen_sha256=m.sha(source/'FROZEN.json'),
        previous_notebook_sha256=m.sha(source/'notebook.ipynb'),input_receipt_sha256={role:m.sha(source/(role+'_publish')/'READBACK.json') for role in receipts},
        refs={role:v['ref'] for role,v in receipts.items()},new_nonce=nonce,reason='WINDOWS_VENV_REDIRECTOR_PARENT_MISMATCH_BEFORE_HOST_ENTRY',
        host_python='C:/Users/28389/anaconda3/python.exe',dataset_creates=0,cloud_submits=0,
        source_module_sha256=m.sha(__file__)))
    return dict(status='NEW_CONTEXT_PREPARED_EXISTING_DATASETS_REUSED',nonce=nonce,base=str(target))

def freeze(base,quota):
    base=Path(base).resolve();reuse=m.read(base/'REUSE.json');source=Path(reuse['source']);q=m.read(quota)
    if m.sha(__file__)!=reuse['source_module_sha256'] or (source/'save').exists():raise ValueError('Rebind source changed or previous cloud save exists')
    if q.get('status')!='ACT_MAINLINE002_TIME_QUOTA_VERIFIED_ADMISSION_PENDING' or q.get('time_quota_verified') is not True or q.get('provider_verified') is not False or time.time()-q['observed_epoch']>300:raise ValueError('Fresh actual time quota required; admission pending')
    seconds=q['quota_seconds']
    if seconds['total_time_allowed']-seconds['time_used']-seconds['time_reserved']<14400:raise ValueError('Insufficient time quota')
    for role,h in reuse['input_receipt_sha256'].items():
        if m.sha(source/(role+'_publish')/'READBACK.json')!=h:raise ValueError('Original input receipt changed')
    grant=m.read(base/'GRANT_IDENTITY.json')
    if grant!=m.read(source/'GRANT_IDENTITY.json') or grant['expires_at_epoch']<=time.time()+2400:raise ValueError('Original short grant stale/different')
    payload=m.read(base/'PAYLOAD_DRAFT.json');payload['grant']=grant['file'];payload['cap_raw']=Path(quota).read_bytes().decode()
    payload['config']['provider_cap_evidence_sha256']=m.sha(quota)
    notebook=m.read(source/'notebook.ipynb');cell=notebook['cells'][0];code=''.join(cell['source']);tree=ast.parse(code)
    assignments=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='payload' for t in n.targets)]
    if len(assignments)!=1:raise ValueError('Original payload assignment ambiguous')
    row=assignments[0];lines=code.splitlines(keepends=True);lines[row.lineno-1:row.end_lineno]=['payload='+repr(payload)+'\n']
    cell['source']=lines;cell['id']='mainline-'+reuse['new_nonce'].replace('-','')[:12]
    import nbformat
    nbformat.validate(nbformat.from_dict(notebook));compile(''.join(lines),'rebound_notebook','exec')
    m.save(base/'notebook.ipynb',notebook)
    host=dict(payload['config'],cold=str(m.old.COLD),provider_cap_evidence=str(Path(quota).resolve()),scope_path=str(Path(m.old.__file__).with_name('SCOPE.json')))
    m.save(base/'HOST_CONFIG.json',host)
    m.save(base/'FROZEN.json',dict(m.read(source/'FROZEN.json'),notebook_sha256=m.sha(base/'notebook.ipynb'),
        quota_sha256=m.sha(quota),quota_path=str(Path(quota).resolve()),plan_sha256=m.sha(base/'PLAN.json'),host_config_sha256=m.sha(base/'HOST_CONFIG.json'),
        provider_admission='PROVIDER_ADMISSION_PENDING',allocated=False,reuse_sha256=m.sha(base/'REUSE.json')))
    return dict(status='FROZEN_NEW_CONTEXT_NO_DATASET_MUTATION',host_python=reuse['host_python'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','freeze']);p.add_argument('--base',type=Path,required=True);p.add_argument('--source',type=Path);p.add_argument('--quota-receipt',type=Path)
    a=p.parse_args();print(json.dumps(prepare(a.source,a.base) if a.command=='prepare' else freeze(a.base,a.quota_receipt)))
