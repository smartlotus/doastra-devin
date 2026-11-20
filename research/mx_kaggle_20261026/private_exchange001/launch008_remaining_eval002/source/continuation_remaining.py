"""Concrete launch008-compatible entry for the prospective remaining tranche."""
import importlib.util
from pathlib import Path
import shutil
import tarfile
import time
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha,atomic
from research.mx_kaggle_20261026.private_exchange001 import packet

PACKAGE='research.mx_kaggle_20261026.private_exchange001.launch008_remaining_eval002'
PREVIOUS='3937dd62b8f3741bc8a49f1fbac1b12874d9ed7ec681776e47ac45c82bfc6c9e'
EXPECTED = {'recovery_metadata.tar.bin': 'd33a1920d9628ff98110bf7098c1168da1b587f6f8f3907d714f5ed44de47322', 'runtime.py': 'd23e300cae055403019bee6d0b32f0408eec9d48d498c2f1f335602e6996264f', 'remaining.py': 'de7d2f17157ef9e772f6703ff77efc55ec157c9f0ca290155d9aedb6ae9acefd', 'packet010.tar.bin': '3eac9bbb59bc44f7888a632661d2fe35b2c13d947961e9438f4968a0aaa80fd9'}  # Replaced by build.py with exact source/recovery byte identities.

def load(path,name,digest):
    if sha(path)!=digest:raise ValueError('Prospective source differs')
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def ready_access(access,value):
    # Original stage_access needs 2715s; leave 285s for config/seal checks.
    # Use the original closed-boundary exchange, never lower its requirement.
    access.cfg['next_unit_validity_seconds']['initial']=3000
    access.boundary('initial','RECOVERY-READY')
    if read(value['bootstrap_path'])['expires_at_epoch']<time.time()+2715:
        raise TimeoutError('Original entry access minimum not met after hydration')
    value['bootstrap_sha256']=sha(value['bootstrap_path'])

def compile_settings(template,expected,output):
    if sha(template)!=expected:raise ValueError('Frozen settings required')
    value=read(template);source=Path(__file__).parent
    for name,digest in EXPECTED.items():
        if sha(source/name)!=digest:raise ValueError('Bound prospective recovery/source changed')
    module=load(source/'remaining.py','mx_remaining_inputs',EXPECTED['remaining.py'])
    restore=Path(value['preparation']).parent/'remaining_inputs';restore.mkdir(mode=0o700)
    with tarfile.open(source/'recovery_metadata.tar.bin') as archive:
        for member in archive:
            name=Path(member.name)
            if not member.isfile() or name.is_absolute() or '..' in name.parts or '\\' in member.name or ':' in member.name:
                raise ValueError('Only safe recovery regular files allowed')
            target=restore/name;target.parent.mkdir(parents=True,exist_ok=True)
            with archive.extractfile(member) as inp,target.open('xb') as out:shutil.copyfileobj(inp,out)
    from research.mx_kaggle_20261026.private_exchange001.binding import MailboxBoundaryAccess
    from research.mx_kaggle_20261026.private_exchange001.mailbox import MXDriveContents
    from research.mx_kaggle_20261026.private_exchange001.runtime import TRANSPORT
    original_source=Path(value['preparation']).parent/'source'
    tr=load(original_source/'MX_DRIVE_TRANSPORT.py','mx_remaining_original_transport',TRANSPORT)
    auth=tr.ShortAuth(value['bootstrap_path']);store=tr.Store(tr.DriveAPI(auth),private=restore/'private/store')
    store.bind_namespace(read(original_source/'MX_NAMESPACE.json'),'mx01')
    boundary_cfg=dict(value,access_path=value['bootstrap_path'],exchange_base=str(restore/'private/exchange'),
        contract_sha256=module.CONTRACT,save_reserve_seconds=180,exchange_timeout_seconds=120,
        next_unit_validity_seconds=dict.fromkeys(('initial','checkpoint','episode','save'),2700))
    access=MailboxBoundaryAccess(boundary_cfg,restore,auth,store,
        mailbox=MXDriveContents(store,value['logical_base'],value['boot_id']))
    class Boundary:
        inflight=False
        index=0
        def ensure(self):
            if self.inflight:raise ValueError('No renewal inside GET')
            if (Path(value['run_root'])/'STOP').exists():raise RuntimeError('STOP before input hydration')
            self.index+=1;access.boundary('initial',f'RECOVERY-CAPSULE-{self.index}')
    paths=module.hydrate_capsules(lambda:store.api,Boundary(),restore/'capsules')
    ready_access(access,value)
    # A finite NEW tranche within the original outer 4800s deadline; no restart.
    wall=min(4800,int(value['provider_deadline_epoch']-time.time())-90)
    if wall<=1200:raise TimeoutError('Insufficient actual remaining outer time for safe tranche')
    value.update(wall_seconds=wall,publication_seconds=600,stop_grace_seconds=600)
    value['job_profile'].update(exchange_timeout_seconds=120,save_reserve_seconds=180,worst_case_safe_boundary_seconds=600,
        next_unit_validity_seconds=dict.fromkeys(('initial','checkpoint','episode','save'),2700))
    free=shutil.disk_usage(value['preparation']).free;floor=2*1024**3;reserve=1024**3
    cap=(free-floor-64*1024**2)//2
    if cap<=reserve:raise ValueError('Original storage floor and recovery reserve required')
    value['job_profile']['storage']=dict(max_output_bytes=cap,min_free_bytes=floor,checkpoint_reserve_bytes=reserve)
    value['remaining_eval_revision']=dict(runtime_sha256=EXPECTED['runtime.py'],remaining_sha256=EXPECTED['remaining.py'],
        restore=dict(evidence=str(restore/'sparse_read001'),terminal=str(restore/'MX_FINAL.json'),
            packet=str(source/'packet010.tar.bin'),**paths))
    value['operational_revision']=dict(schema='mx008.remaining-eval.prospective001',source_sha256=sha(__file__),
        new_tranche_wall_seconds=wall,outer_provider_seconds=4800,prior008_remains_closed=True,new_updates=0,new_episodes_max=22)
    atomic(Path(output),value);return dict(settings_sha256=sha(output),measured_profile_pass=False)

def continue_prepared(previous_entry,admission,admission_sha,receipt_sha,settings,settings_sha):
    previous=load(previous_entry,'mx_original_continuation002',PREVIOUS)
    if sha(settings)!=settings_sha:raise ValueError('Frozen prospective settings required')
    values=read(settings);source=Path(__file__).parent;configure=packet.configure
    def revised_configure(*args):
        result=configure(*args);cfg=read(result['runtime_config'])
        target=Path(values['preparation'])/'package'/Path(PACKAGE.replace('.','/'));target.mkdir(parents=True,exist_ok=False)
        for name in ['runtime.py','remaining.py']:
            if sha(source/name)!=EXPECTED[name]:raise ValueError('Prospective implementation changed')
            with (source/name).open('rb') as inp,(target/name).open('xb') as out:shutil.copyfileobj(inp,out)
        cfg['remaining_eval_revision']=values['remaining_eval_revision']
        revised=Path(result['runtime_config']).with_name('RUNTIME_REMAINING_EVAL001.json');atomic(revised,cfg)
        return dict(result,runtime_config=str(revised),runtime_sha256=sha(revised))
    process=previous.subprocess
    class Routing:
        def __getattr__(self,key):return getattr(process,key)
        def run(self,argv,**kwargs):
            argv=list(argv)
            if argv[2:5]!=['-m','research.mx_kaggle_20261026.private_exchange001.runtime','supervise']:raise ValueError('Unexpected supervisor route')
            argv[3]=PACKAGE+'.runtime';return process.run(argv,**kwargs)
    packet.configure=revised_configure;previous.subprocess=Routing()
    try:return previous.resume(admission,admission_sha,receipt_sha,settings,settings_sha)
    finally:packet.configure=configure;previous.subprocess=process
