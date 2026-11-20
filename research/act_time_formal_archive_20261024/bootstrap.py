"""Cold restore and bind the existing scientific job; no allocation or dispatch."""
from pathlib import Path
import importlib.util
import os
import uuid
from research.act_time_20261021.formal_contract import read,file_sha
from research.act_time_20261021.formal_ledger import durable_new
from research.act_time_20261021.formal_access import BoundaryPause
from research.pusht_formal_eval_20261024.range_inputs import restore_input
from .cold_prepare import preflight,prepare,asset,sources,EXECUTOR
from .cold_access import Boundary,identity
from .job_binding import bind


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def validate_vm(base,execution):
    if execution.get('execution_owner_thread')!=EXECUTOR or execution.get('remote_base')!=str(base):
        raise ValueError('Actual sole executor package required')
    if not str(base).startswith('/content/'):
        raise ValueError('Cloud-only cold restore required')
    for key in ('notebook_uuid','boot_id'):
        if str(uuid.UUID(execution[key]))!=execution[key]:raise ValueError('Canonical VM identity required')
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip()!=execution['boot_id']:
        raise ValueError('Actual VM boot differs')


def execute(base,plan,execution):
    base=Path(base).resolve();sources(base,plan)
    validate_vm(base,execution)
    contract=read(asset(base,plan['contract']));namespace=asset(base,plan['namespace'])
    access_identity=identity(contract,plan['expected_restored_contract']['sha256'],execution,read(namespace))
    transport=load(asset(base,plan['transport']),'formal36_cold_transport')
    io=load(asset(base,plan['bounded_io']),'formal36_cold_io')
    auth=transport.ShortAuth(base/'private/access.json')
    api=transport.DriveAPI(auth);store=transport.Store(api,private=base/'private/cold_provider')
    def stop():
        if (base/'STOP').exists():raise BoundaryPause('STOP before cold preparation work')
    def probe(rid):
        path=base/'cold_probes'/(rid+'.json')
        durable_new(path,dict(access_identity,request_id=rid))
        with io.bounded(120):
            return store.put(path,'act_time','cold-'+execution['notebook_uuid']+'-'+rid,file_sha(path),path.stat().st_size)
    boundary=Boundary(base,access_identity,auth,probe,
        required_seconds=plan['access_exchange']['required_validity_seconds'],
        initial_sha256=execution['initial_access_sha256'])
    stop()
    with (base/'BOOTSTRAP.claim').open('x') as stream:stream.write(str(os.getpid()))
    with io.bounded(120):store.bind_namespace(read(namespace),'act_time')
    # Actual write/full readback before expensive restoration, using this VM's access.
    initial=probe('initial')
    if (initial.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or initial.get('parent_id')!=access_identity['namespace_parent_id']):
        raise ValueError('Cold initial provider probe failed')
    durable_new(base/'COLD_PROVIDER_PROBE.json',initial)
    def get(ref,path):
        stop();restore_input(ref,path,api,boundary,bounded=io.bounded);stop()
    downloads=plan.get('preparation_downloads',[])
    if downloads:
        if len(downloads)!=1:raise ValueError('Only the verified backbone may be omitted from source packet')
        row=downloads[0];bound=contract['bindings']['backbone']
        if (row['asset']!={k:bound[k] for k in ('path','bytes','sha256')}
                or any(row['provider'][k]!=bound[k] for k in ('bytes','sha256'))):
            raise ValueError('Original backbone provider identity differs')
        target=(base/row['asset']['path']).resolve();target.relative_to(base)
        get(row['provider'],target);asset(base,row['asset'])
    preflight(base,plan)
    result=prepare(base,plan,lambda:api,boundary,get,stop)
    boundary.handoff();stop()
    job=bind(base,plan,execution)
    durable_new(base/'BOOTSTRAP_READY.json',dict(
        status='INPUTS_AND_JOB_BOUND_NATIVE_EXECUTION_NOT_STARTED',
        execution=execution,python=result['python'],environment=result['environment'],
        job_sha256=file_sha(base/'SCIENTIFIC_JOB.json'),model_calls=0,native_calls=0))
    return job
