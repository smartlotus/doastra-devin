"""Mounted007 supervisor and original MX worker; root-owned launch only."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

from research.pusht_act_pool_20261021.portable_unit.manifest import atomic, read, sha
from research.mx_kaggle_20261025 import scientific_entry
from research.mx_kaggle_20261025.bounded import members
from .binding import installed_worker, MailboxBoundaryAccess, request_id
from .mailbox import MXDriveContents, PARENT

PLAN='4a7df23fb3e4cfcbd591a5e5fde445173984ff64fb501161c79c53a9fe82f719'
CONTRACT='f6060a1f5ef8c8e87cf36fa34712eb8b056b46e076af1040ef779dcab1cc17dd'
TRANSPORT='442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1'


def validate(config, expected_sha):
    if sha(config)!=expected_sha: raise ValueError('Root-frozen runtime config required')
    cfg=read(config)
    if cfg.get('schema')!='mx.kaggle.private-exchange-runtime001' or cfg.get('plan_sha256')!=PLAN:
        raise ValueError('Exact mounted007 runtime binding required')
    if cfg.get('automatic_replay') is not False or cfg.get('resume') is not False:
        raise ValueError('Fresh owned execution only; never replay an unknown job')
    for key in ('wall_seconds','publication_seconds','stop_grace_seconds'):
        if type(cfg.get(key)) not in (int,float) or not math.isfinite(cfg[key]) or cfg[key]<=0:
            raise ValueError('Explicit finite root runtime safety profile required')
    if cfg['wall_seconds']<=cfg['publication_seconds']+cfg['stop_grace_seconds']:
        raise ValueError('Publication and safe-stop reserve exceed runtime')
    job=read(cfg['job_config'])
    if sha(cfg['job_config'])!=cfg['job_config_sha256'] or job['contract_sha256']!=CONTRACT:
        raise ValueError('Caller-frozen original job config required')
    package=Path(job['package_root']);overlay=read(package/'MX_EXECUTION_OVERLAY.json')
    if overlay['manifest_sha256']!=cfg['overlay_manifest_sha256'] or sha(package/'MX_EXECUTION_PACKET.json')!=cfg['overlay_manifest_sha256']:
        raise ValueError('Root-frozen overlay identity required')
    manifest=read(package/'MX_EXECUTION_PACKET.json')
    if overlay['files']!={n:manifest['files'][n] for n in manifest['overlay_files']}:
        raise ValueError('Overlay inventory differs from sealed packet')
    for name,ref in overlay['files'].items():
        from research.pusht_act_pool_20261021.portable_unit.manifest import inside
        path=inside(package,name)
        if sha(path)!=ref['sha256'] or path.stat().st_size!=ref['bytes']:
            raise ValueError('Staged overlay changed')
    if job.get('resume',False) is not False or cfg['stop_grace_seconds']<job['worst_case_safe_boundary_seconds']:
        raise ValueError('Original safe-boundary grace or fresh-run binding differs')
    for key in ('initial','checkpoint','episode','save'):
        if not 120<=job['next_unit_validity_seconds'][key]<=3500: raise ValueError('Original measured validity required')
    if any(type(job['storage'].get(k)) is not int or job['storage'][k]<=0 for k in ('min_free_bytes','checkpoint_reserve_bytes','max_output_bytes')):
        raise ValueError('Original storage profile required')
    if job['namespace']['parent_id']!=PARENT or job['namespace']['line']!='mx01':
        raise ValueError('Exact existing MX namespace required')
    if job['transport_sha256']!=TRANSPORT or sha(job['transport_path'])!=TRANSPORT:
        raise ValueError('Exact original Drive source required')
    if not cfg.get('boot_id') or not cfg.get('logical_base') or job['endpoint']!=cfg['endpoint']:
        raise ValueError('Owned cloud identity required')
    return cfg,job


def worker(config,expected_sha):
    cfg,job=validate(config,expected_sha)
    from research.act_time_mix_20261021.formal_v1.cloud_entry import linux_identity
    from mx_io_common import bounded
    admission=read(Path(cfg['control'])/'SUPERVISOR_OWNER.json')
    if admission['owner']!=linux_identity(os.getppid()) or admission['config_sha256']!=expected_sha:
        raise ValueError('Exact live owning supervisor required before scientific entry')
    remaining=admission['science_deadline_monotonic']-time.monotonic()
    if remaining<=0:raise TimeoutError('Original supervisor science deadline exhausted')
    with bounded(remaining), installed_worker(lambda store:MXDriveContents(store,cfg['logical_base'],cfg['boot_id'])):
        result=scientific_entry.execute(cfg['preparation'],PLAN,cfg['job_config'],cfg['job_config_sha256'])
    atomic(Path(cfg['control'])/'WORKER_RETURN.json',dict(result=result))
    return result


def archive_run(run, archive, min_free):
    run,archive=Path(run),Path(archive)
    files=[]
    for p in sorted(run.rglob('*')):
        if 'private' in p.relative_to(run).parts: continue
        if p.is_symlink(): raise ValueError('Run archive symlink refused')
        if p.is_file():files.append(p)
    if shutil.disk_usage(archive.parent).free<sum(p.stat().st_size for p in files)+min_free+64*1024**2:
        raise ValueError('Final archive capacity insufficient; retain original generations')
    with tarfile.open(archive,'x') as output:
        for p in files:output.add(p,arcname='run/'+p.relative_to(run).as_posix(),recursive=False)
    return dict(bytes=archive.stat().st_size,sha256=sha(archive),members=len(files))


def relay_log(path, cursor, seen):
    # Only the post-upload notice is safe. STATE may precede mailbox REQUEST and
    # would make original Exchange permanently fail on an early missing object.
    with Path(path).open('rb') as source:
        source.seek(cursor);raw=source.read()
    complete=raw.rfind(b'\n')+1
    for line in raw[:complete].splitlines():
        try:value=json.loads(line)
        except (ValueError,UnicodeError):continue
        if not isinstance(value,dict) or set(value)!={'mx_boundary_request_id'}:continue
        rid=request_id(value['mx_boundary_request_id'])
        if rid not in seen:
            print(json.dumps(dict(mx_boundary_request_id=rid)),flush=True);seen.add(rid)
    return cursor+complete


def supervise(config,expected_sha):
    cfg,job=validate(config,expected_sha)
    if sys.platform!='linux': raise RuntimeError('Kaggle Linux supervisor required')
    # Existing binding checks completed preparation, exact interpreter/source and STOP.
    command=scientific_entry.command(cfg['preparation'],PLAN,cfg['job_config'],cfg['job_config_sha256'])
    control=Path(cfg['control']);run=Path(job['run_root']);stop=run/'STOP'
    if run.exists(): raise FileExistsError('Fresh run only; existing/UNKNOWN run not replayable')
    for private in (control,Path(job['access_path']).parent,Path(job['exchange_base']),run):
        private.resolve().relative_to(Path('/tmp'))
    control.mkdir(parents=True,exist_ok=False,mode=0o700)
    os.umask(0o077)
    from research.act_time_mix_20261021.formal_v1.cloud_entry import close_child,linux_identity
    deadline=time.monotonic()+cfg['wall_seconds'];child=None;owner=None;seen=set();close_error=None;cursor=0
    atomic(control/'SUPERVISOR_OWNER.json',dict(owner=linux_identity(os.getpid()),config_sha256=expected_sha,
        science_deadline_monotonic=deadline-cfg['publication_seconds']))
    final=dict(status='INCOMPLETE',endpoint=cfg['endpoint'],contract_sha256=CONTRACT,
               terminal_provider_commit=False,provider_release_verified=False)
    argv=[command['argv'][0],'-B','-m',__package__+'.runtime','worker','--config',str(Path(config).resolve()),'--sha256',expected_sha]
    with (control/'child.log').open('xb') as log:
        try:
            child=subprocess.Popen(argv,cwd=command['cwd'],env=command['env'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            owner=linux_identity(child.pid);atomic(control/'OWNER.json',owner)
            while child.poll() is None:
                cursor=relay_log(control/'child.log',cursor,seen)
                if stop.exists() or time.monotonic()>=deadline-cfg['publication_seconds']-cfg['stop_grace_seconds']:
                    close_child(child,owner,stop,cfg['stop_grace_seconds'],linux_identity);break
                time.sleep(.5)
        except BaseException as exc:
            final['supervisor_error_type']=type(exc).__name__
        finally:
            if child is not None:
                try:close_child(child,owner,stop,cfg['stop_grace_seconds'],linux_identity)
                except BaseException as exc:close_error=type(exc).__name__
            log.flush();os.fsync(log.fileno())
    if child is None:
        atomic(Path(cfg['public_result']),dict(final,status='NO_CHILD_STARTED'))
        return final
    if close_error is not None:
        final.update(status='UNKNOWN_CHILD_CLOSEOUT_NO_ARCHIVE',closeout_error_type=close_error)
        atomic(Path(cfg['public_result']),final);return final
    live=members(child.pid)
    atomic(control/'CHILD_EXIT.json',dict(owner=owner,returncode=child.returncode,live_group_members=live))
    final['child_exit']=dict(owner=owner,returncode=child.returncode,live_group_members=live,stdout_closed=True)
    if live:
        final['status']='UNKNOWN_LIVE_DESCENDANTS_NO_ARCHIVE'
    else:
        try:
            from mx_io_common import bounded
            from research.act_time_mix_20261021.formal_v1.output_transport import publish
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('Original runtime deadline exhausted')
            with bounded(remaining):
                spec=importlib.util.spec_from_file_location('mx_kaggle_original_drive',job['transport_path'])
                tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
                auth=tr.ShortAuth(job['access_path']);store=tr.Store(tr.DriveAPI(auth),private=control/'private/publication')
                store.bind_namespace(job['namespace'],'mx01')
                access=MailboxBoundaryAccess(job,run,auth,store,mailbox=MXDriveContents(store,cfg['logical_base'],cfg['boot_id']))
                archive=control/'FINAL.tar';identity=archive_run(run,archive,job['storage']['min_free_bytes'])
                class Boundary:
                    inflight=False
                    sequence=0
                    def ensure(self):
                        if self.inflight:raise ValueError('No renewal during part publication')
                        self.sequence+=1;access.boundary('save',f'FINAL-PART-{self.sequence:04}',save_only=True)
                reference=publish(archive,control/'final_parts',store,Boundary(),'MX-FORMAL-'+CONTRACT[:12]+'-FINAL')
                final.update(status='CLOSED_ARCHIVE_PERSISTED_REQUIRES_ROOT_ACCEPTANCE',terminal_provider_commit=True,
                             provider=reference,archive=identity,child_returncode=child.returncode)
        except BaseException as exc: final['publication_error_type']=type(exc).__name__
    atomic(Path(cfg['public_result']),final)
    print(json.dumps(dict(mx_terminal_status=final['status'],terminal_provider_commit=final['terminal_provider_commit'])),flush=True)
    return final


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['validate','worker','supervise'])
    p.add_argument('--config',required=True);p.add_argument('--sha256',required=True);a=p.parse_args()
    if a.command=='validate':validate(a.config,a.sha256);print('CONFIG_ONLY_NOT_ADMITTED');return
    if a.command=='worker':worker(a.config,a.sha256)
    else:
        result=supervise(a.config,a.sha256)
        return 0 if result.get('terminal_provider_commit') and result.get('child_returncode')==0 else 2

if __name__=='__main__':raise SystemExit(main())
