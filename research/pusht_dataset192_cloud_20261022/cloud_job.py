"""Download96 original raw archives, CPU export, publish; no native collection."""
from pathlib import Path
import argparse,hashlib,json,os,platform,signal,subprocess,sys,time,zipfile
from common import read,write,sha,unpack,pack,disk

def main(base):
    import drive_transport as public
    base=Path(base).resolve();cfg=read(base/'JOB_CONFIG.json');access=base/'private/access.json'
    with (base/'EXPORT_OWNER.claim').open('x') as f:f.write(str(os.getpid()));f.flush();os.fsync(f.fileno())
    api=public.DriveAPI(public.ShortAuth(access));store=public.Store(api,private=base/'private/store')
    store.bind_namespace(read(base/'NAMESPACE.json'),'mainline')
    def guard(reserve=600):
        if (base/'STOP').exists():raise RuntimeError('Owner STOP; no new export operation')
        if time.time()+reserve>=read(access)['expires_at_epoch']:raise TimeoutError('Actual access save reserve reached')
        disk(base)
    def stage(name,**kw):write(base/'STATE.json',dict(stage=name,epoch=time.time(),**kw))
    def get(ref,target):
        guard();disk(base,ref['bytes']);target=Path(target);pending=target.with_suffix(target.suffix+'.pending')
        with pending.open('xb') as f:
            count=api.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],f);f.flush();os.fsync(f.fileno())
        if count!=ref['bytes'] or sha(pending)!=ref['sha256']:raise ValueError('Original provider object bytes differ')
        os.replace(pending,target);return dict(ref,local=str(target))
    def child(args,name):
        guard();stage(name)
        with (base/(name+'.log')).open('xb') as log:
            p=subprocess.Popen(list(map(str,args)),stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
            identity=dict(pid=p.pid,start_ticks=int(Path(f'/proc/{p.pid}/stat').read_text().rsplit(')',1)[1].split()[19]),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
            write(base/(name+'_OWNER.json'),identity)
            while p.poll() is None:
                if (base/'STOP').exists() or time.time()+300>=read(access)['expires_at_epoch']:
                    p.terminate()
                    try:p.wait(timeout=10)
                    except subprocess.TimeoutExpired:p.kill();p.wait(timeout=10)
                    break
                time.sleep(1)
            log.flush();os.fsync(log.fileno())
        write(base/(name+'_EXIT.json'),dict(child=identity,exit_code=p.returncode,stdout_closed=True))
        if p.returncode!=0:raise RuntimeError(name+' failed; partial output remains unqualified')
    downloaded={};final=None
    try:
        guard();stage('PROVIDER_PROBE');write(base/'PROBE.json',dict(task_id=cfg['task_id'],endpoint=cfg['endpoint'],native=0))
        probe=store.put(base/'PROBE.json','mainline','data192-'+cfg['notebook_uuid'][:8]+'-probe',sha(base/'PROBE.json'),4096)
        write(base/'PROBE_RECEIPT.json',probe)
        if sys.platform!='linux' or sys.version_info[:2]!=(3,13) or platform.machine()!='x86_64':raise ValueError('Original LinuxCP313x86_64 platform required')
        if sha(base/'SOURCE_PACKET.tar')!=cfg['source_packet_sha256']:raise ValueError('Source packet differs')
        unpack(base/'SOURCE_PACKET.tar',base/'packet',32*1024**2)
        for name,ref in read(base/'packet/PACKET_MANIFEST.json').items():
            p=(base/'packet'/name).resolve();p.relative_to(base/'packet')
            if p.stat().st_size!=ref['bytes'] or sha(p)!=ref['sha256']:raise ValueError('Source/input snapshot differs:'+name)
        stage('RESTORE_NUMPY_ONLY');get(cfg['environment_ref'],base/'environment.tar')
        unpack(base/'environment.tar',base/'wheelhouse',128*1024**2)
        wheels=base/'wheelhouse';manifest=read(wheels/'manifest.json')
        if sha(wheels/'manifest.json')!=cfg['environment_manifest_sha256']:raise ValueError('Original wheelhouse manifest differs')
        selected=[]
        for ref in manifest['assets']:
            path=(wheels/ref['path']).resolve();path.relative_to(wheels)
            if path.stat().st_size!=ref['bytes'] or sha(path)!=ref['sha256']:raise ValueError('Wheelhouse member drift')
            if path.name.startswith('numpy-2.2.6-') and 'cp313' in path.name:selected.append((path,ref))
        if len(selected)!=1:raise ValueError('Exactly one pinned NumPy2.2.6 CP313 wheel required')
        wheel,ref=selected[0]
        (base/'numpy.lock').write_text('numpy==2.2.6 --hash=sha256:'+ref['sha256']+'\n')
        child([sys.executable,'-m','venv','--without-pip',base/'venv'],'CREATE_NUMPY_VENV');py=base/'venv/bin/python'
        child([sys.executable,'-m','pip','--python',py,'install','--no-index','--no-deps','--require-hashes','--find-links',wheel.parent,'-r',base/'numpy.lock'],'INSTALL_LOCKED_NUMPY')
        refs=read(base/'packet/inputs/RAW_REFERENCES.json')
        if len(refs)!=96 or sum(v['bytes'] for v in refs.values())!=cfg['raw_download_bytes']:raise ValueError('Fixed96 original archive set differs')
        (base/'raw').mkdir();stage('DOWNLOAD_ORIGINAL96',completed=0)
        for root,ref in refs.items():
            if not root.isdigit():raise ValueError('Explicit source root required')
            downloaded[root]=get(ref,base/'raw'/(root+'.tar'));write(base/'RAW_DOWNLOADED.json',downloaded)
            stage('DOWNLOAD_ORIGINAL96',completed=len(downloaded))
        child([py,'-B',base/'packet/source/research/pusht_dataset192_cloud_20261022/compute.py','--base',base],'ACTUAL_EXPORT_AND_RELOCATED_READERS')
        compute=read(base/'COMPUTE_RESULT.json')
        if compute['status']!='REAL_EXPORTED_DATA_RELOCATED_READER_STATS_SOURCE_PASS':raise ValueError('Portable data validation missing')
        guard();stage('PACK_ADMITTED_DATA');artifact=base/'DATA192.tar';packed=pack(base/'portable_independent_root',artifact)
        guard();stage('PUBLISH_FINAL_DATA');ref=store.put(artifact,'mainline','data192-'+cfg['notebook_uuid'][:8]+'-portable',packed['sha256'],packed['bytes'])
        final=dict(status='DATA192_PORTABLE_PROVIDER_COMMITTED',artifact=ref,compute_result=compute,raw_archives_verified=96,
                   actual_native_calls=0,actual_model_calls=0,actual_training_updates=0)
    except Exception as exc:
        final=dict(status='DATA192_EXPORT_INCOMPLETE_NO_REPLAY',error_type=type(exc).__name__,raw_archives_verified=len(downloaded),
                   actual_native_calls=0,actual_model_calls=0,actual_training_updates=0,partial_arrays_not_admitted=True)
        write(base/'PARTIAL_EXPORT.json',final)
        if time.time()+120<read(access)['expires_at_epoch']:
            try:final['partial_receipt']=store.put(base/'PARTIAL_EXPORT.json','mainline','data192-'+cfg['notebook_uuid'][:8]+'-partial',sha(base/'PARTIAL_EXPORT.json'),128*1024)
            except Exception as failure:final['partial_provider_error_type']=type(failure).__name__
    final.update(task_id=cfg['task_id'],endpoint=cfg['endpoint'],notebook_uuid=cfg['notebook_uuid'],source_packet_sha256=cfg['source_packet_sha256'],
                 pool_contract_id=cfg['pool_contract_id'],collection_contract_id=cfg['collection_contract_id'],remote_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    write(base/'FINAL.json',final);stage('CLOSED',status=final['status'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);a=p.parse_args();main(a.base)
