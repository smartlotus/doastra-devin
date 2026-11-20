"""One original ACT capsule read on a fresh CPU; no training or restoration."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

try:
    from .reader import verify
except ImportError:
    from reader import verify


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    with Path(path).open('x',encoding='utf8') as output:
        json.dump(value,output,sort_keys=True,allow_nan=False)
        output.flush()
        os.fsync(output.fileno())


def validate(scope,cfg,boot,now):
    if scope['task_id']!=cfg['task_id'] or scope['task_id']!='ACT-VM-LOSS-STEP250-READBACK-20261024':
        raise ValueError('Exact audit task required')
    absence=scope['original_absence']
    if (absence['account']['assignments']!=[] or absence['uuid']['endpoint'] is not None
            or absence['uuid']['response_type']!='GetAssignmentResponse'
            or now<=max(absence['account']['epoch'],absence['uuid']['epoch'])):
        raise ValueError('Original absence evidence required; not a release receipt')
    if (scope['max_new_assignments']!=1 or scope['replacement_attempts']!=0
            or scope['optimizer_updates']!=0 or scope['model_loads']!=0
            or scope['native_calls']!=0 or scope['original_objects_written']!=0):
        raise ValueError('Readback-only scope required')
    if not boot or boot==scope['expected']['producer_boot_id']:
        raise ValueError('Independent boot required')
    if scope['reference']['bytes']!=618946560 or scope['expected']['model_id']!='96_7101' or scope['expected']['step']!=250:
        raise ValueError('Original step250 capsule required')


def main(base):
    base=Path(base).resolve()
    cfg=read(base/'JOB_CONFIG.json');scope=read(base/'SCOPE.json')
    if sys.platform!='linux' or sha(base/'SCOPE.json')!=cfg['scope_sha256']:
        raise ValueError('Frozen Linux audit required')
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    validate(scope,cfg,boot,time.time())
    for name,digest in cfg['remote_sources'].items():
        path=(base/name).resolve();path.relative_to(base)
        if sha(path)!=digest:raise ValueError('Frozen reader source changed')
    context={k:cfg[k] for k in ('task_id','endpoint','notebook_uuid','work_unit_id','unit_manifest_sha256')}
    owner=dict(pid=os.getpid(),boot_id=boot,
        start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))
    write(base/'VERIFIER_OWNER.json',owner)
    import drive_transport as public
    api=public.DriveAPI(public.ShortAuth(base/'private/access.json'))
    store=public.Store(api,private=base/'private/provider')
    store.bind_namespace(read(base/'NAMESPACE.json'),'mainline')
    def persist(path,label):
        return store.put(path,'mainline','act-loss-'+cfg['notebook_uuid']+'-'+label,sha(path),65536)
    def stop():
        expiry=min(read(base/'private/access.json')['expires_at_epoch'],
                   cfg['actual_runtime_proxy_expiry_epoch'],cfg['actual_sdk_expiry_epoch'])
        return (base/'STOP').exists() or time.time()+300>=expiry
    result=dict(context,verifier=owner,original_absence=scope['original_absence'],
                model_loads=0,optimizer_updates=0,native_calls=0,original_objects_written=0)
    try:
        if stop():raise RuntimeError('STOP or actual access margin before storage probe')
        write(base/'PROBE.json',dict(context,verifier=owner))
        result['storage_probe']=persist(base/'PROBE.json','probe')
        result['audit']=verify(api,scope['reference'],scope['expected'],boot,stop)
        if any(name in sys.modules for name in ('torch','mujoco','tensorflow')):
            raise ValueError('Unexpected model or native runtime import')
        result['status']='ACT_ORIGINAL_STEP250_FULL_SHA_PASS_NOT_RESTORED'
    except Exception as error:
        result.update(status='ACT_ORIGINAL_STEP250_READBACK_INCOMPLETE',error_type=type(error).__name__)
    result['completed_epoch']=time.time()
    write(base/'VERIFIER_RESULT.json',result)
    try:result['artifact']=persist(base/'VERIFIER_RESULT.json','result')
    except Exception as error:
        result.update(status='ACT_READBACK_PROOF_PERSISTENCE_UNCONFIRMED',publication_error_type=type(error).__name__)
    write(base/'FINAL.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',type=Path,required=True)
    main(parser.parse_args().base)
