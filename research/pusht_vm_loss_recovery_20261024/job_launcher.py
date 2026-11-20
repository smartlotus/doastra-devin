"""One cloud child, exact cwd/default CLI namespace, tiny durable host terminal."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time

def read(p):return json.loads(Path(p).read_bytes())
def write(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,allow_nan=False);f.flush();os.fsync(f.fileno())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def bind_cli_namespace(base,public,api,namespace):
    base=Path(base).resolve()
    if Path.cwd().resolve()!=base or public.ROOT.resolve()!=base or public.PRIVATE.resolve()!=base/'.runtime/drive_transport_20261021/private':raise ValueError('Actual child/CLI ROOT or cwd differs')
    result=public.Store(api).bind_namespace(namespace,'mainline')
    mapping=read(public.PRIVATE/'namespaces.json')
    if mapping.get('mainline')!={'id':namespace['parent_id'],'status':'READY'}:raise ValueError('Default CLI namespace was not selected')
    return dict(status='DEFAULT_WORKER_CLI_NAMESPACE_BOUND',cwd=str(base),ROOT=str(public.ROOT),PRIVATE=str(public.PRIVATE),namespace=result,folder_creation=False)

def main(base):
    base=Path(base).resolve();os.chdir(base);cfg=read(base/'JOB_CONFIG.json')
    import drive_transport as public
    if sha(base/'drive_transport.py')!=cfg['transport_sha256']:raise ValueError('Frozen Drive transport differs')
    auth=public.ShortAuth(base/'private/access.json');api=public.DriveAPI(auth)
    try:write(base/'CLI_NAMESPACE_READY.json',bind_cli_namespace(base,public,api,read(base/'NAMESPACE.json')))
    except Exception as error:
        write(base/'HOST_BOOTSTRAP_FAILURE.json',dict(status='CLI_NAMESPACE_BIND_FAILED_BEFORE_CLOUD_CHILD',error_type=type(error).__name__,cloud_child_created=False,task_id=cfg['task_id'],endpoint=cfg['endpoint'],notebook_uuid=cfg['notebook_uuid']))
        return
    with (base/'job_stdout.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-B',str(base/'cloud_job.py'),'--base',str(base)],cwd=base,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        owner=dict(pid=child.pid,start_ticks=int(Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19]),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
        write(base/'JOB_STARTED.json',owner)
        cutoff=min(cfg['actual_access_expiry_epoch'],cfg['actual_runtime_proxy_expiry_epoch'],cfg['actual_sdk_expiry_epoch'])
        while child.poll() is None:
            if time.time()+900>=cutoff and not (base/'STOP').exists():write(base/'STOP',dict(reason='OBSERVED_ACCESS_OR_PROXY_UPDATE_RESERVE',actual_boundary=cutoff))
            time.sleep(1)
        code=child.returncode;log.flush();os.fsync(log.fileno())
    ended=dict(child=owner,exit_code=code,stdout_closed=True);write(base/'HOST_JOB_EXIT.json',ended)
    cloud=read(base/'FINAL.json') if (base/'FINAL.json').is_file() else dict(status='CLOUD_CHILD_EXIT_WITHOUT_FINAL')
    final=dict(task_id=cfg['task_id'],endpoint=cfg['endpoint'],notebook_uuid=cfg['notebook_uuid'],work_unit_id=cfg['work_unit_id'],unit_manifest_sha256=cfg['unit_manifest_sha256'],remote_boot_id=owner['boot_id'],child_exit=ended,status=cloud['status'],cloud=cloud)
    write(base/'HOST_FINAL_CORE.json',final)
    try:
        store=public.Store(api);p=base/'HOST_FINAL_CORE.json'
        final['host_final_provider_ref']=store.put(p,'mainline','act-loss-reader-'+cfg['notebook_uuid'][:8]+'-host-final',sha(p),128*1024)
    except Exception as error:final['host_final_provider_error_type']=type(error).__name__
    write(base/'HOST_FINAL.json',final)

if __name__=='__main__':main(sys.argv[1])
