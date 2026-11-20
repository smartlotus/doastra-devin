"""Concrete B1 evaluation lifecycle using the existing T1 Drive Objects/Store.

Invoked on an already assigned Linux VM, with root-staged immutable assets and
the original B1_EXCHANGE_BASE. No allocation, credential invention or download.
"""
import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from .contract import read, sha, digest
from .execution import immutable
from .evaluation_job import run_job, validate_job, HISTORICAL
from .deployment_binding import verify_deployment
from .prepare_case import prepare
from research.b1_formal30_20261024.runtime import create, prepare_child, restore_exchange, verify_integration_sources
from research.b1_formal30_20261024.training_sequence import identity
from research.b1_formal30_20261024.job_launcher import group_members
from research.pusht_formal_act_20261024.portable_unit.provider_persistence import archive_files
from research.pusht_formal_act_20261024.portable_unit.access_boundary import complete_unit

TIER='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
SOURCE_MODULES=tuple(__package__+'.'+name for name in (
    'production_hooks','evaluation_job','diagnostic_worker','model_diagnostics','execution','contract',
    'worker','native_audit','prepare_case','deployment_binding','diagnostic_evidence','process_tree'))+(
    'research.b1_formal30_20261024.runtime','research.b1_formal30_20261024.training_sequence',
    'research.b1_formal30_20261024.job_launcher',
    'research.pusht_formal_act_20261024.portable_unit.provider_persistence',
    'research.pusht_formal_act_20261024.portable_unit.access_boundary')


def source_bindings():
    """Read-only source fingerprints for root's prospective job freeze."""
    from importlib import import_module
    names=set(SOURCE_MODULES)
    for name in SOURCE_MODULES:
        for index in range(1,len(name.split('.'))):names.add('.'.join(name.split('.')[:index]))
    return {name:sha(import_module(name).__file__) for name in sorted(names)
            if getattr(import_module(name),'__file__',None)}


def link_tree(source, destination, *, floor_bytes=0):
    """New immutable input view; never mutate hardlinked inputs or credentials."""
    source=Path(source).resolve();destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=False)
    for path in sorted(source.rglob('*')):
        if '__pycache__' in path.parts:continue
        if path.is_symlink():raise ValueError('No symlink input members')
        if path.is_file():
            target=destination/path.relative_to(source);target.parent.mkdir(parents=True,exist_ok=True)
            try:os.link(path,target)
            except OSError:
                if shutil.disk_usage(destination).free<floor_bytes+path.stat().st_size:
                    raise OSError('Preserve frozen storage floor before input copy')
                shutil.copyfile(path,target)
            if sha(path)!=sha(target):raise ValueError('Input view differs')


def supervised(command, base, seconds, *, cwd, environment, stop_files, grace_seconds):
    from .process_tree import supervise
    return supervise(command, base, seconds, cwd=cwd, environment=environment,
                     stop_files=stop_files, grace_seconds=grace_seconds)

class ProductionHooks:
    def __init__(self,job,registration,staging,directory,boundary,*,started_epoch):
        self.job,self.registration,self.staging=job,registration,staging
        self.directory=Path(directory).resolve();self.boundary=boundary
        self.objects=boundary.controlled.objects;self.deadline=started_epoch+job['budget']['max_job_seconds']
        self.matrix=None;self.diagnostic_bases={};self.case_bases={}
        self.deployment=Path(staging['deployment']).resolve()
        self.stop_files=[self.directory/'STOP',Path(boundary.base)/'STOP']

    def publish(self,path,generation,cap,*,closeout=False):
        """Actual existing Store PUT/full-byte readback; ambiguous write blocks all."""
        if time.time()>=self.deadline:raise TimeoutError('Job publication deadline')
        before=(sha(path),Path(path).stat().st_size)
        restore_exchange(self.boundary.controlled)
        # The original signal-based IO bound preserves a stricter outer timer;
        # it covers credential preparation as well as Store.put/readback.
        from io_common import bounded
        with bounded(max(.001,self.deadline-time.time())):
            with complete_unit(self.boundary,closeout=closeout):
                proof=self.objects.put(path,generation,cap,closeout=closeout)
        if (proof.get('tier')!=TIER or not proof.get('file_id') or proof.get('sha256')!=before[0]
                or proof.get('bytes')!=before[1] or proof.get('parent_id')!=self.objects.parent
                or before!=(sha(path),Path(path).stat().st_size)):
            raise ValueError('Actual B1 object readback differs')
        return proof

    def reserve_job(self,started,job):
        if read(started)['deadline_epoch']>self.deadline+1:
            raise ValueError('Entry initialization cannot extend whole-job budget')
        # Original tuple-search protocol generalized to the exact full job ID.
        # A cold VM has no old local journal; absence of local files is not
        # permission to repeat the same provider generation.
        parent=self.objects.parent
        if not parent or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in parent):
            raise ValueError('Actual namespace identifier required')
        query="'"+parent+"' in parents and trashed = false and name contains 'b1eval_"+job['job_id']+"'"
        from io_common import bounded
        with bounded(max(.001,self.deadline-time.time())):
            with complete_unit(self.boundary):
                response=self.objects.api.request('GET','https://www.googleapis.com/drive/v3/files',params=dict(
                    q=query,pageSize=1000,fields='files(id,name),nextPageToken,incompleteSearch'))
                try:existing=response.json()
                finally:response.close()
        if existing.get('incompleteSearch') or existing.get('nextPageToken') or 'files' not in existing:
            raise ValueError('Incomplete original provider-generation search')
        if existing['files']:
            immutable(self.directory/'EXISTING_JOB_OBJECTS.json',dict(files=existing['files'],automatic_replay=False))
            raise RuntimeError('Original job provider objects exist; reconcile without replay')
        # Two explicit objects: full frozen input scope, then its opening marker.
        scope=archive_files(self.directory/'JOB_SCOPE.tar',{'JOB.json':self.directory/'JOB.json',
                            'REGISTRATION.json':self.directory/'REGISTRATION.json',
                            'STAGING.json':self.directory/'STAGING.json'})
        proof=self.publish(scope,'b1eval_'+job['job_id']+'_scope',self.staging['max_small_archive_bytes'])
        immutable(self.directory/'JOB_SCOPE_PROVIDER.json',proof)
        marker=self.publish(started,'b1eval_'+job['job_id']+'_reserved',self.staging['max_small_archive_bytes'])
        immutable(self.directory/'JOB_PROVIDER_RECEIPT.json',marker)

    def historical_base(self,ref):return Path(self.staging['historical_base'])

    def inputs(self,base,model_id):
        if shutil.disk_usage(self.directory).free<self.staging['min_free_bytes']:
            raise OSError('Frozen input/output storage floor unmet')
        base.mkdir(parents=True,exist_ok=False)
        link_tree(self.deployment,base/'deployment',floor_bytes=self.staging['min_free_bytes'])
        link_tree(self.staging['models'][model_id],base/'first_inference',floor_bytes=self.staging['min_free_bytes'])
        # Stage only the four registered teacher arrays, not the full dataset.
        teacher=Path(self.staging['teacher_contract'])
        offline=base/'offline_inputs';offline.mkdir()
        shutil.copyfile(teacher,offline/'OFFLINE_TEACHER_PREFIX_CONTRACT.json')
        from research.pusht_formal_act_20261024.portable_unit.manifest import inside
        for row in read(teacher)['source_files'].values():
            source=inside(Path(self.staging['teacher_root']).resolve(),row['path'])
            if sha(source)!=row['sha256']:raise ValueError('Original teacher array differs')
            target=inside(offline.resolve(),row['path']);target.parent.mkdir(parents=True,exist_ok=True)
            try:os.link(source,target)
            except OSError:shutil.copyfile(source,target)
        return base

    def prepare_diagnostic(self,model_id,job):
        from io_common import bounded
        remaining=self.deadline-time.time()-self.job['budget']['closeout_seconds']
        if remaining<=0:raise TimeoutError('No diagnostic preparation time remains')
        with bounded(remaining):base=self.inputs(self.directory/'diagnostics'/model_id,model_id)
        self.diagnostic_bases[model_id]=base
        return base

    def run(self,command,base,bound):
        prepare_child(self.boundary)
        reserve=self.job['budget']['closeout_seconds']
        remaining=self.deadline-time.time()-reserve
        if bound>remaining:raise TimeoutError('Child complete bound does not fit actual job deadline')
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',MUJOCO_GL='osmesa',
                 PYOPENGL_PLATFORM='osmesa',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONPATH=str(self.deployment))
        # A separately frozen interpreter is mandatory; host Python is not assumed.
        command=[self.staging['python'],*command[1:]]
        return supervised(command,base,bound,cwd=self.deployment,environment=env,
                          stop_files=[*self.stop_files,Path(base)/'STOP'],
                          grace_seconds=self.staging['termination_grace_seconds'])

    def output_files(self,base,*,diagnostic=False):
        base=Path(base);files={}
        # Explicit evidence allowlist prevents access tokens/input weights leaking.
        for path in base.glob('*.json'):
            if path.is_symlink():raise ValueError('Linked output rejected')
            files[path.name]=path
        for tree in ('supervised','native','model_offline16'):
            for path in (base/tree).rglob('*'):
                if path.is_file():
                    if path.is_symlink():raise ValueError('Linked output rejected')
                    name=path.relative_to(base).as_posix()
                    if diagnostic and name.startswith('model_offline16/'):
                        name='offline_prefix/'+name.split('/',1)[1]
                    files[name]=path
        return files

    def archive_publish(self,base,files,label,*,closeout=True):
        from io_common import bounded
        remaining=self.deadline-time.time()
        if remaining<=0:raise TimeoutError('No archive/publication time remains')
        with bounded(remaining):return self._archive_publish(base,files,label,closeout=closeout)

    def _archive_publish(self,base,files,label,*,closeout=True):
        base=Path(base);folder=base/'delivery';folder.mkdir(exist_ok=False)
        cap=self.staging['max_result_archive_bytes']
        size=sum(p.stat().st_size for p in files.values())
        if size>cap:raise ValueError('Frozen result storage cap')
        if shutil.disk_usage(base).free<self.staging['min_free_bytes']+size+10240+2048*len(files):
            raise OSError('Preserve frozen storage floor before result archive')
        hashes={name:sha(path) for name,path in files.items()}
        archive=archive_files(folder/'FULL_RESULT.tar',files)
        immutable(folder/'INTENT.json',dict(files=hashes,sha256=sha(archive),bytes=archive.stat().st_size))
        proof=self.publish(archive,'b1eval_'+self.job['job_id']+'_'+label,cap,closeout=closeout)
        if any(sha(files[k])!=v for k,v in hashes.items()):raise ValueError('Evidence changed during publication')
        immutable(folder/'PROVIDER.json',proof)
        return archive,proof

    def persist_diagnostic(self,base,finished):
        base=Path(base)
        self.require_closed(base)
        archive,proof=self.archive_publish(base,self.output_files(base,diagnostic=True),'offline_'+base.name)
        out=base/'model_offline16'
        if not (out/'RESULT.json').exists():return None  # Original failure archive is still retained.
        immutable(out/'PROVIDER_RECEIPT.json',proof)
        return dict(result_sha256=sha(out/'RESULT.json'),provider_receipt_sha256=sha(out/'PROVIDER_RECEIPT.json'),
                    persistence_kind='ARCHIVE_MEMBER',archive_path=archive.relative_to(base).as_posix(),archive_prefix='offline_prefix')

    def native_hooks(self,matrix,remaining_seconds):
        self.matrix=matrix
        return self

    def prepare(self,key,case):
        from io_common import bounded
        remaining=self.deadline-time.time()-self.job['budget']['closeout_seconds']
        if remaining<=0:raise TimeoutError('No native preparation time remains')
        with bounded(remaining):return self._prepare(key,case)

    def _prepare(self,key,case):
        base=self.inputs(self.directory/'cases'/key,case['model_id'])
        source=(Path(self.staging['historical_base']) if case['model_id']==HISTORICAL
                else self.diagnostic_bases[case['model_id']])
        link_tree(source/'model_offline16',base/'model_offline16')
        ref=self.matrix['offline16'][case['model_id']]
        archive=source/ref['archive_path'];target=base/ref['archive_path']
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            try:os.link(archive,target)
            except OSError:shutil.copyfile(archive,target)
        # Diagnostic delivery archive is an immutable input; native output uses
        # separate native_delivery to avoid colliding with its archive path.
        prepare(base,self.directory/'MATRIX_CONTRACT.json',self.directory/'REGISTRATION.json',
                self.staging['native_template'],self.staging['single_scope'],key)
        self.case_bases[key]=base
        return base

    def reserve(self,started,base):
        base=Path(base);scope=read(base/'NATIVE_CONTRACT.json')
        marker=base/'STUDENT_DISPATCH.json'
        immutable(marker,dict(root=scope['root'],model_sha256=scope['model_sha256'],
                  contract_sha256=sha(base/'NATIVE_CONTRACT.json'),state='RESERVED_NOT_OPENED',
                  reservation_sha256=sha(started),matrix_contract_id=self.matrix['contract_id']))
        proof=self.publish(marker,'b1eval_'+self.job['job_id']+'_'+scope['case_id']+'_reserved',
                           self.staging['max_small_archive_bytes'])
        immutable(base/'STUDENT_DISPATCH_PROVIDER.json',proof)

    def persist(self,base,finished):
        base=Path(base);self.require_closed(base)
        files=self.output_files(base);files['FINISHED.json']=Path(finished)
        destination=base/'native_delivery';destination.mkdir(exist_ok=False)
        self.archive_publish(destination,files,'native_'+base.name)

    def persist_job(self,directory,finished):
        for tree in ('diagnostics','cases'):
            for base in (self.directory/tree).glob('*'):
                if base.is_dir():self.require_closed(base)
        files={p.name:p for p in self.directory.glob('*.json')}
        for tree in ('diagnostics','cases'):
            for base in (self.directory/tree).glob('*'):
                if not base.is_dir() or base.is_symlink():continue
                prefix=base.relative_to(self.directory).as_posix()+'/'
                files.update({prefix+k:v for k,v in self.output_files(base).items()})
                for delivery in ('delivery','native_delivery'):
                    for path in (base/delivery).rglob('*'):
                        if path.is_file() and not path.is_symlink():
                            files[path.relative_to(self.directory).as_posix()]=path
        for path in (self.directory/'matrix').rglob('*.json'):
            if path.is_file() and not path.is_symlink():files[path.relative_to(self.directory).as_posix()]=path
        target=self.directory/'closeout';target.mkdir(exist_ok=False)
        self.archive_publish(target,files,'job_closeout')

    def require_closed(self,base):
        folder=Path(base)/'supervised'
        if (folder/'UNRESOLVED_CHILD.json').exists():
            raise RuntimeError('Original child closure unresolved; retain local evidence, no snapshot of live writer')
        if not (folder/'OWNER.json').exists():return  # No spawned child recorded.
        if not (folder/'EXIT.json').exists():
            raise RuntimeError('Original child closure unresolved; retain local evidence, no snapshot of live writer')
        owner=read(folder/'OWNER.json');end=read(folder/'EXIT.json')
        expected={k:v for k,v in owner.items() if k!='process_group'}
        if end.get('child')!=expected or end.get('process_group_empty') is not True or end.get('stdout_closed') is not True:
            raise ValueError('Original supervised child closure differs')


def main(job_path,registration_path,staging_path,directory):
    if sys.platform!='linux':raise ValueError('Production entry requires the assigned Linux VM')
    began=time.time();job=read(job_path);registration=read(registration_path)
    validate_job(job,registration)
    if sha(staging_path)!=job['staging_sha256']:raise ValueError('Frozen staging mapping differs')
    staging=read(staging_path);directory=Path(directory).resolve()
    if directory.exists():raise FileExistsError('New exact job directory required; reconcile old attempt')
    if sha(staging['python'])!=staging['python_sha256']:raise ValueError('Actual interpreter differs')
    if job['production_sources']!=source_bindings():raise ValueError('Complete actual lifecycle source binding differs')
    if set(staging['models'])!=set(job['matrix_blueprint']['models']):raise ValueError('Six exact staged packages required')
    for key in ('max_small_archive_bytes','max_result_archive_bytes','min_free_bytes'):
        if type(staging[key]) is not int or staging[key]<=0:raise ValueError('Explicit positive storage caps/floor required')
    grace=staging['termination_grace_seconds']
    if type(grace) not in (int,float) or not 0<grace<min(r['reserved_seconds'] for r in job['diagnostics'].values()):
        raise ValueError('Finite termination reserve must fit each diagnostic bound')
    package=Path(staging['deployment']).resolve()
    for model in job['matrix_blueprint']['models'].values():outer=verify_deployment(package,job['matrix_blueprint'],model)
    verify_integration_sources(package,outer)
    exchange=Path(os.environ['B1_EXCHANGE_BASE']).resolve();config=read(exchange/'JOB_CONFIG.json')
    if config['endpoint']!=staging['endpoint'] or sha(exchange/'JOB_CONFIG.json')!=staging['exchange_config_sha256']:
        raise ValueError('Actual assigned endpoint/config differs')
    # Never put private/access.json or its contents in a staging/report archive.
    if not (exchange/'private/access.json').is_file():raise ValueError('Actual access projection missing')
    directory.mkdir(parents=True,exist_ok=False)
    immutable(directory/'ENTRY.json',dict(started_epoch=began,job_id=job['job_id'],staging_sha256=sha(staging_path)))
    shutil.copyfile(staging_path,directory/'STAGING.json')
    if sha(directory/'STAGING.json')!=job['staging_sha256']:raise ValueError('Staging changed during entry')
    def request_stop(signum,frame):(directory/'STOP').touch(exist_ok=True)
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    _,boundary=create(package,outer)
    hooks=ProductionHooks(job,registration,staging,directory,boundary,started_epoch=began)
    return run_job(job,registration,directory,hooks,started_epoch=began)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('job','registration','staging','run'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args();result=main(args.job,args.registration,args.staging,args.run)
    print(result['status'])
    raise SystemExit(0 if result['error'] is None else 2)
