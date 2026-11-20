"""Cold inputs on the already assigned B1 VM; no allocation or model calls."""
from pathlib import Path
import os
import subprocess
import sys
import time
from .runtime import bootstrap,prepare_child,ScopedStop
from .deployment import assemble
from .training_sequence import identity
from research.pusht_dataset192_cloud_20261022.common import unpack,disk,sha
from research.pusht_formal_act_20261024.portable_unit.manifest import read,atomic,inside


def command(base,label,argv,boundary,*,cwd=None):
    """One immutable cold-operation dispatch; outer launcher owns this process."""
    base=Path(base);folder=base/'cold_children'/label;folder.mkdir(parents=True,exist_ok=False)
    boundary.ensure()
    atomic(folder/'INTENT.json',dict(argv=list(map(str,argv))))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    if cwd is not None:env['PYTHONPATH']=str(cwd)
    with (folder/'stdout.log').open('xb') as log:
        child=subprocess.Popen(list(map(str,argv)),cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
        owner={'pid':child.pid}
        try:
            owner=identity(child.pid);atomic(folder/'OWNER.json',owner)
            # An environment installer is a closed operation. STOP is checked
            # before and after it; never terminate another process by PID.
            deadline=time.monotonic()+boundary.operation_seconds
            while child.poll() is None:
                remaining=deadline-time.monotonic()
                if remaining<=0:raise subprocess.TimeoutExpired(list(map(str,argv)),boundary.operation_seconds)
                if (base/'STOP').exists() and not (folder/'STOP_OBSERVED.json').exists():
                    atomic(folder/'STOP_OBSERVED.json',dict(child=owner,waiting_for_closed_operation=True))
                try:child.wait(timeout=min(15,remaining))
                except subprocess.TimeoutExpired:continue
        except BaseException as error:
            (base/'STOP').touch(exist_ok=True)
            if child.poll() is None:
                error.cold_child=child  # Preserve the exact Popen handle for outer reconciliation.
                atomic(folder/'UNRESOLVED_CHILD.json',dict(child=owner,release_eligible=False,
                    reason='Cold command did not close within its credential operation reserve'))
            raise
        finally:
            if child.poll() is not None:
                log.flush();os.fsync(log.fileno());log.close()
                atomic(folder/'EXIT.json',dict(child=owner,exit_code=child.returncode,stdout_closed=True))
    if child.returncode:raise RuntimeError('Cold child failed: '+label)
    if (base/'STOP').exists():raise ScopedStop('STOP after closed cold operation')


def prepare(base,source,index_path,expected_index_sha256,specification):
    """Restore original full archives and validate the actual prospective reader.

    Caller must bind all arguments in the new host ticket, and own the outer
    child lifecycle. This return is not qualification or release eligibility.
    """
    base,source=Path(base).resolve(),Path(source).resolve()
    if sys.platform!='linux' or sys.version_info[:2]!=(3,13):
        raise ValueError('Original Linux CPython3.13 wheelhouse required')
    objects,boundary=bootstrap(source,index_path,expected_index_sha256)
    index=read(index_path);environment=read(source/'evidence/TRAINING_ENVIRONMENT_INPUT.json')
    dataset=index['dataset_provider'];ref=environment['provider_ref']
    if (ref['bytes']!=4531578880 or ref['sha256']!='2827b64e9e1a98e5fdc84c198ede4e617e2e61e396893cbbdcaa98a3b20b8b7f'
            or dataset['bytes']!=474852433 or dataset['sha256']!='ad2eac2dcb2e8717163805e0f4aaaff204475663f774833e68a37ddd0125ba21'):
        raise ValueError('Original admitted archives required')
    with (base/'COLD_PREPARATION.claim').open('x') as stream:stream.write(str(os.getpid()))
    disk(base,3*ref['bytes']+dataset['bytes']+2*1024**3)
    # Producer packet_bytes excludes its final manifest. Use the original 2GiB
    # packet bound, while the complete archive SHA still fixes exact contents.
    for name,item,limit in [('environment',ref,16*1024**3),('original_data',dataset,2*1024**3)]:
        boundary.ensure();archive=base/(name+'.tar')
        from research.b1_range_restore_20261024 import restore as restore_ranges
        from io_common import bounded
        proof=restore_ranges(item,archive,objects,boundary,bounded)
        if archive.stat().st_size!=item['bytes'] or sha(archive)!=item['sha256']:
            raise ValueError('Actual provider archive differs')
        atomic(base/(name.upper()+'_BYTE_RESTORE.json'),proof)
        boundary.ensure();unpack(archive,base/name,limit)
    env=base/'environment'
    for row in read(env/'manifest.json')['assets']:
        path=inside(env,row['relative_path'])
        if path.stat().st_size!=row['size_bytes'] or sha(path)!=row['sha256']:
            raise ValueError('Original training wheelhouse member differs')
    python=base/'venv/bin/python'
    command(base,'CREATE_VENV',[sys.executable,'-m','venv','--without-pip',base/'venv'],boundary)
    command(base,'INSTALL_FIXED_WHEELS',[sys.executable,'-m','pip','--python',python,'install','--no-index',
        '--require-hashes','--find-links',env/'wheels','-r',env/'linux_requirements.lock'],boundary)
    command(base,'PIP_CHECK',[sys.executable,'-m','pip','--python',python,'check'],boundary)
    from .native_environment import restore as restore_native
    restore_native(base,objects,boundary,read(source/'evidence/NATIVE_ENVIRONMENT_INPUT.json'))
    deployment=base/'deployment'
    current=assemble(base/'original_data',source,index_path,source/'evidence/TRAINING_ENVIRONMENT_INPUT.json',specification,deployment)
    # A separate interpreter avoids carrying bootstrap's standalone T1 modules
    # into the deployment. The real full-data reader is required before models.
    code='from pathlib import Path;from cubeplace_unit.worker import load_inputs;from portable_unit.environment import qualify_environment;r=Path(".").resolve();o,c=load_inputs(r,True);qualify_environment(r,o);print(o["contract_id"],c["contract_id"])'
    command(base,'ACTUAL_INPUT_AND_ENVIRONMENT_READER',[python,'-B','-c',code],boundary,cwd=deployment)
    prepare_child(boundary)
    result=dict(status='COLD_INPUTS_VALIDATED_QUALIFICATION_REQUIRED',python=str(python),deployment=str(deployment),
        deployment_contract_id=current['contract_id'],model_calls=0,release_eligible=False)
    atomic(base/'COLD_PREPARED.json',result)
    return result
