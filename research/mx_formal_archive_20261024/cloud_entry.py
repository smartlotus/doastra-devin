"""Standalone Linux wrapper for the formal child and its immutable final archive."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import shutil


def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    with Path(p).open('x') as out:json.dump(v,out);out.flush();os.fsync(out.fileno())


def close_child(child,owner,stop_path,grace,identity):
    """Only a retained matching process may be signalled; no live-writer archive."""
    if child is None:return None
    if child.poll() is None:
        if identity(child.pid)!=owner:raise RuntimeError('Retained child identity mismatch; no signal or terminal snapshot')
        if stop_path.parent.exists() and not stop_path.exists():stop_path.write_text('Wrapper safe closeout\n')
        try:child.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            if identity(child.pid)!=owner:raise RuntimeError('Child identity changed before termination')
            child.terminate()
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if identity(child.pid)!=owner:raise RuntimeError('Child identity changed before kill')
                child.kill();child.wait(timeout=5)
    return child.poll()


def linux_identity(pid):
    return dict(pid=pid,start_ticks=int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]),
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def run(base):
    from case_binding import extract,sha
    cfg=read(base/'CLOUD_CONFIG.json');work=base/'work';work.mkdir()
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    spec=importlib.util.spec_from_file_location('mx_formal_drive',base/'drive_transport.py')
    tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
    if sha(base/'drive_transport.py')!=cfg['transport_sha256']:raise ValueError('Drive source differs')
    auth=tr.ShortAuth(base/'private/access.json');api=tr.DriveAPI(auth)
    store=tr.Store(api,private=base/'private/publication');store.bind_namespace(read(base/'NAMESPACE.json'),'mx01')
    result=dict(status='FAILED_OR_INCOMPLETE',actual_optimizer_updates='UNKNOWN_NO_RECEIPT')
    child=None;owner=None;exit_code=None;bootstrap_access=None
    def phase(name):tr.save(base/'STATE.json',dict(phase=name,endpoint=cfg['endpoint'],epoch=time.time()))
    def get(label,target):
        ref=cfg['references'][label]
        with target.open('xb') as out:api.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],out)
        if sha(target)!=ref['sha256']:raise ValueError('Provider asset differs')
    try:
        if sys.version_info[:2]!=(3,13):raise RuntimeError('Pinned CPython3.13 required')
        phase('RESTORE_SOURCE_PACKAGE')
        get('package',work/'package.tar');extract(work/'package.tar',work/'package')
        package=work/'package';contract=package/cfg['contract_path']
        if sha(contract)!=cfg['contract_sha256']:raise ValueError('Scientific contract changed in package')
        if cfg.get('input_materialization')=='CLOUD_VERIFIED_INPUTS':
            sys.path.insert(0,str(package))
            from research.act_time_mix_20261021.formal_v1.cloud_inputs import metadata_ready,materialize
            from research.act_time_mix_20261021.formal_v1.access_worker import BoundaryAccess
            metadata_ready(package,read(contract),cfg['input_downloads'])
            bootstrap_cfg=dict(cfg['job'],endpoint=cfg['endpoint'],contract_sha256=cfg['contract_sha256'],
                               access_path=str(base/'private/access.json'),exchange_base=str(base/'exchanges'))
            bootstrap_access=BoundaryAccess(bootstrap_cfg,base,auth,store)
            bootstrap_access.boundary('initial','ENVIRONMENT')
        phase('RESTORE_ENVIRONMENT')
        from research.act_time_mix_20261021.formal_v1.range_inputs import get as get_ranges
        from mx_io_common import bounded
        proof=get_ranges(cfg['references']['environment'],work/'environment.tar',api,tr,
                         bootstrap_access,base,bounded)
        write(work/'ENVIRONMENT_RANGE_RESTORE.json',proof)
        extract(work/'environment.tar',work/'frozen')
        subprocess.run([sys.executable,'-m','venv','--without-pip',str(work/'venv')],check=True)
        python=work/'venv/bin/python'
        with (work/'install.log').open('xb') as log:
            subprocess.run([sys.executable,'-m','pip','--python',str(python),'install','--no-index','--require-hashes',
                '--find-links',str(work/'frozen/wheels'),'-r',str(work/'frozen/linux_requirements.lock')],stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run([sys.executable,'-m','pip','--python',str(python),'check'],stdout=log,stderr=subprocess.STDOUT,check=True)
        phase('RESTORE_FORMAL_INPUTS')
        if bootstrap_access is not None:
            class InputBoundary:
                inflight=False
                sequence=0
                def ensure(self):
                    if self.inflight:raise ValueError('No credential renewal during input object GET')
                    self.sequence+=1;bootstrap_access.boundary('save',f'INPUT-{self.sequence:04}')
            materialize(package,dict(contract_path=cfg['contract_path'],input_downloads=cfg['input_downloads'],storage=cfg['job']['storage']),
                        lambda:api,InputBoundary(),work)
        job_cfg=dict(cfg['job'],package_root=str(package),contract_path=cfg['contract_path'],contract_sha256=cfg['contract_sha256'],
                     run_root=str(work/'run'),access_path=str(base/'private/access.json'),exchange_base=str(base/'exchanges'),
                     transport_path=str(base/'drive_transport.py'),transport_sha256=cfg['transport_sha256'],namespace=read(base/'NAMESPACE.json'),endpoint=cfg['endpoint'])
        write(work/'JOB_CONFIG.json',job_cfg)
        env=dict(os.environ,**cfg['environment_overrides'],PYTHONPATH=str(package))
        if (base/'STOP').exists():raise RuntimeError('Stopped at restored-input boundary; no formal child')
        if bootstrap_access is not None:bootstrap_access.boundary('initial','FULL-INPUT-VALIDATION')
        phase('FORMAL_CHILD')
        with (work/'child.log').open('xb') as log:
            child=subprocess.Popen([str(python),'-B','-m','research.act_time_mix_20261021.formal_v1.job',str(work/'JOB_CONFIG.json')],
                cwd=package,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:ticks=int(Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19])
            except FileNotFoundError:ticks='UNKNOWN_EARLY_EXIT'
            owner=dict(pid=child.pid,start_ticks=ticks,boot_id=boot)
            write(base/'HOST_OWNER.json',dict(owner=owner,endpoint=cfg['endpoint'],notebook_uuid=cfg['notebook_uuid']))
            exit_code=child.wait();log.flush();os.fsync(log.fileno())
        ended=dict(child=owner,exit_code=exit_code,stdout_closed=True,epoch=time.time())
        write(base/'HOST_JOB_EXIT.json',ended)
        if (work/'run/RESULT.json').exists():result=read(work/'run/RESULT.json')
    except BaseException as exc:
        write(work/'WRAPPER_ERROR.json',dict(error_type=type(exc).__name__))
    finally:
        if child is not None:
            try:
                exit_code=close_child(child,owner,work/'run/STOP',cfg['child_stop_grace_seconds'],linux_identity)
                if exit_code is None:raise RuntimeError('Child still active')
                if not (base/'HOST_JOB_EXIT.json').exists():
                    write(base/'HOST_JOB_EXIT.json',dict(child=owner,exit_code=exit_code,stdout_closed=True,epoch=time.time()))
            except BaseException as exc:
                write(base/'HOST_FINAL.json',dict(endpoint=cfg['endpoint'],notebook_uuid=cfg['notebook_uuid'],
                    contract_sha256=cfg['contract_sha256'],terminal_provider_commit=False,
                    status='UNKNOWN_LIVE_WRITER_NO_TERMINAL_ARCHIVE',error_type=type(exc).__name__))
                return 2
        counters={};bad_tail=False
        for p in (work/'run').glob('training/*/CALLS_*.jsonl'):
            for line in p.read_text().splitlines():
                try:key=json.loads(line)['event'];counters[key]=counters.get(key,0)+1
                except (ValueError,KeyError):bad_tail=True
        result['confirmed_optimizer_updates']=counters.get('optimizer_returned',0)
        result['actual_optimizer_updates']=counters.get('optimizer_returned',0) if exit_code==0 and not bad_tail else 'UNKNOWN_PARTIAL_SEE_CONFIRMED_CALLS'
        result['actual_call_counts']=counters;result['truncated_call_tail']=bad_tail
        archive=work/'final.tar'
        archive_payload=sum(p.stat().st_size for p in (work/'run').rglob('*') if p.is_file())
        if shutil.disk_usage(work).free<archive_payload+cfg['job']['storage']['min_free_bytes']+64*1024**2:
            write(base/'HOST_FINAL.json',dict(endpoint=cfg['endpoint'],notebook_uuid=cfg['notebook_uuid'],
                contract_sha256=cfg['contract_sha256'],result=result,terminal_provider_commit=False,
                status='NO_FINAL_ARCHIVE_CAPACITY_ORIGINAL_GENERATIONS_PRESERVED'))
            return 2
        with tarfile.open(archive,'x') as tf:
            for p in sorted((work/'run').rglob('*')):
                if p.is_file() and 'private' not in p.relative_to(work/'run').parts:
                    tf.add(p,arcname='run/'+p.relative_to(work/'run').as_posix(),recursive=False)
            for name in ('WRAPPER_ERROR.json','child.log','install.log'):
                if (work/name).exists():tf.add(work/name,arcname=name,recursive=False)
            for p in sorted((work/'dataset_transport').glob('*.json')):
                tf.add(p,arcname='input_transport/'+p.name,recursive=False)
        final=dict(endpoint=cfg['endpoint'],notebook_uuid=cfg['notebook_uuid'],contract_sha256=cfg['contract_sha256'],
                   owner_thread=cfg['owner_thread'],child_exit=read(base/'HOST_JOB_EXIT.json') if (base/'HOST_JOB_EXIT.json').exists() else None,
                   scientific_child_started=child is not None,archive_closed_before_publication=True,
                   result=result,terminal_provider_commit=False,release='ORIGINAL_HOST_REQUIRED')
        try:
            if bootstrap_access is None:raise ValueError('Final shard publication requires the bound access boundary')
            from research.act_time_mix_20261021.formal_v1.output_transport import publish
            phase('FINAL_PARTS_PUBLICATION')
            class OutputBoundary:
                inflight=False
                sequence=0
                def ensure(self):
                    if self.inflight:raise ValueError('No renewal during final part publication')
                    self.sequence+=1;bootstrap_access.boundary('save',f'FINAL-PART-{self.sequence:04}',save_only=True)
            ref=publish(archive,work/'final_parts',store,OutputBoundary(),'MX-FORMAL-'+cfg['contract_sha256'][:12]+'-FINAL')
            final.update(terminal_provider_commit=True,provider=ref)
        except BaseException as exc:
            final['publication_error_type']=type(exc).__name__
            if (work/'final_parts/COMMITTED_PARTS.json').exists():final['partial_final_parts']=read(work/'final_parts/COMMITTED_PARTS.json')
        write(base/'HOST_FINAL.json',final)
    return 0 if exit_code==0 and final['terminal_provider_commit'] else 2


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();raise SystemExit(run(a.base))
