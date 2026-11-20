"""Explicit prospective relay wiring; original scientific sources stay untouched."""
import argparse
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from research.act_eval_suffix_kaggle_20261026.prospective_mainline001.relay import Contents,WorkerRelay,PARENT,KEYS,context_check,read,sha,replace

BOUNDARY_SHA='35f5928360bb10415ae01cb5666dae2774c286c2c2ae9551b9379e3cc71ab204'
TRANSPORT_SHA='77961ab7581281f27f08dd2dbf61a9e7525c808a9e5dde5867a7f20b60eb59aa'

def initial_reserve(access,now=None):
    if read(access)['expires_at_epoch']<=(time.time() if now is None else now)+1200:
        raise ValueError('Initial grant lacks original1200s reserve')

def load(path,name,expected):
    if sha(path)!=expected:raise ValueError('Original source differs')
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def validate(cfg):
    context_check(cfg['context'])
    if (cfg['schema']!='act-mainline-prospective001.v1' or cfg['qualification_queries']!=4
        or cfg['eligible_episodes']!=376 or cfg['preserved_failures']!=7 or cfg['preserved_unknown']!=1
        or cfg['prior_qualification_queries_lower_bound']!=8 or cfg['old_attempt_remaining_queries']!=0
        or cfg['retry'] is not False or type(cfg['wall_seconds']) is not int
        or not 480<cfg['wall_seconds'] or not cfg['wall_seconds']+10<=cfg['provider_cap_seconds']<=43200):raise ValueError('Explicit finite prospective scope plus10s closeout reserve required')
    if cfg['context']['source_packet_sha256']!=cfg['source_packet_sha256']:raise ValueError('Packet context mismatch')
    if sha(cfg['provider_cap_evidence'])!=cfg['provider_cap_evidence_sha256']:raise ValueError('Actual provider cap evidence binding required')
    if sha(cfg['scope_path'])!=cfg['scope_sha256']:raise ValueError('Prospective scope differs')
    return cfg

def setup(cfg,private,access,*,windows=False,deadline):
    cold=Path(cfg['cold']);context=cfg['context'];config=read(cold/'CONFIG.json')
    if sha(cold/'CONFIG.json')!=cfg['config_sha256']:raise ValueError('Frozen configuration differs')
    for name,h in config['source_sha256'].items():
        p=(cold/name).resolve();p.relative_to(cold.resolve())
        if sha(p)!=h:raise ValueError('Frozen scientific source differs')
    transport=load(cold/'runtime_assets/drive_transport.py','prospective_mainline_transport',TRANSPORT_SHA)
    if windows:
        # Same existing native lock/save adapter as CPU005; no authentication here.
        from research.act_time_kaggle_20261026.revision005.windows_store_bridge import load as pinned_load,STORAGE
        dependency=pinned_load(STORAGE/'publish_assets.py','_mainline_publish_dependency')
        previous=sys.modules.get('publish_assets');sys.modules['publish_assets']=dependency
        try:adapter=pinned_load(STORAGE/'publish_assets_windows_v2.py','_mainline_windows_adapter')
        finally:
            if previous is None:sys.modules.pop('publish_assets',None)
            else:sys.modules['publish_assets']=previous
        transport.lock=adapter.native_lock;transport.save=adapter.native_save
    store=transport.Store(transport.DriveAPI(transport.ShortAuth(Path(access))),private=Path(private)/'store')
    namespace=read(cold/'runtime_assets/namespace-mainline.json')
    if namespace.get('line')!='mainline' or namespace.get('parent_id')!=PARENT:raise ValueError('Original mainline parent required')
    store.bind_namespace(namespace,'mainline') # GET validation and local journal; no folder creation.
    sys.path.insert(0,str(cold/'runtime_assets'))
    try:boundary=load(cold/'runtime_assets/boundary.py','prospective_original_boundary',BOUNDARY_SHA)
    finally:sys.path.pop(0)
    from research.act_eval_suffix_kaggle_20261026.prospective_mainline004_prefix_order.read_retry import contents_class
    return store,boundary,contents_class(Contents,transport.TransportError,deadline)(store,cfg['worker_base'],context)

def worker(cfg):
    """Run on exact assigned Linux boot, before original outer/bootstrap launcher."""
    started=time.monotonic();validate(cfg)
    EXPECTED='3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]'
    if sys.platform!='linux' or sys.version!=EXPECTED:raise ValueError('Original exact Linux interpreter required')
    base=Path(cfg['worker_base']);cold=Path(cfg['cold'])
    if base.resolve()!=cold.resolve():raise ValueError('Staged cold root must be owned /tmp worker base')
    job=read(base/'JOB_CONFIG.json')
    if {k:job[k] for k in KEYS}!=cfg['context']:raise ValueError('Actual root-staged job differs')
    claim=base/'PROSPECTIVE_RELAY.claim'
    with claim.open('x') as f:f.write(str(os.getpid()))
    if (base/'STOP').exists():raise RuntimeError('STOP before any provider exchange')
    access=base/'private/access.json'
    # Do not expose the credential body or begin expensive restore with a short grant.
    initial_reserve(access)
    store,boundary,contents=setup(cfg,base/'private/relay',access,deadline=started+cfg['wall_seconds'])
    relay=WorkerRelay(base,contents,allow_drain=True);ended=threading.Event();errors=[]
    def mirror():
        try:
            while not ended.is_set():
                if relay.tick()=='STOP':return
                ended.wait(1)
        except BaseException as e:
            errors.append(type(e).__name__);(base/'STOP').touch(exist_ok=True)
    thread=threading.Thread(target=mirror,daemon=True);thread.start()
    child=None
    try:
        # Original from_manifest constructs the original activation proof and original WorkerBoundary.
        sys.path.insert(0,str(cold))
        import research
        research.__path__.append(str(cold/'research'))
        from research.pusht_formal_act_20261024.portable_unit.access_boundary import from_manifest
        source=Path(from_manifest.__code__.co_filename)
        if sha(source)!=sha(cold/'research/pusht_formal_act_20261024/portable_unit/access_boundary.py'):
            raise ValueError('Executing original access-boundary source differs')
        runtime=read(cold/read(cold/'CONFIG.json')['runtime_manifest']['path'])
        os.environ.update(DOASTRA_ACCESS_FILE=str(access),DOASTRA_PROVIDER_PRIVATE=str(base/'private/provider'),
            DOASTRA_EXCHANGE_BASE=str(base),DOASTRA_PROVIDER_ENDPOINT=cfg['context']['endpoint'])
        original=from_manifest(base,runtime)
        original.ensure(force=True) # Host CONFIRM and READY before restore, even with a valid cached grant.
        if errors or (base/'STOP').exists():raise RuntimeError('Relay failed/stopped before restore')
        env=dict(os.environ,PYTHONPATH=str(cold),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONSAFEPATH='1')
        command=[sys.executable,'-B','-s','-P','-m','research.act_eval_suffix_20261024.outer_launcher','--base',str(base)]
        with (base/'outer_stdout.log').open('xb') as log:
            child=subprocess.Popen(command,cwd=base,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while child.poll() is None:
                left=cfg['wall_seconds']-(time.monotonic()-started)
                if left<=0:
                    (base/'STOP').touch(exist_ok=True)
                    raise TimeoutError('Outer supervisor must close all owned descendants; UNKNOWN')
                time.sleep(min(1,left))
        if child.returncode or errors:raise RuntimeError('Original child or relay failed; no replay')
    finally:
        ended.set();thread.join(timeout=2)
        if thread.is_alive() or (child is not None and child.poll() is None):
            (base/'STOP').touch(exist_ok=True)
            raise RuntimeError('Active writer retained for outer supervisor closeout; UNKNOWN')

def supervise_worker(config):
    from research.act_eval_suffix_kaggle_20261026.prospective_mainline001.owned import supervise
    cfg=validate(read(config));base=Path(cfg['worker_base'])
    if (base/'STOP').exists():raise RuntimeError('STOP before dispatch')
    claim=base/'PROSPECTIVE_SUPERVISOR.json'
    with claim.open('x') as f:json.dump(dict(pid=os.getpid(),config_sha256=sha(config)),f)
    command=[sys.executable,'-B','-m',__spec__.name,'worker','--config',str(config),'--worker-child']
    supervise(command,base/'STOP',cfg['wall_seconds'])

def host(cfg,private,guard):
    started=time.monotonic();validate(cfg);private=Path(private);private.mkdir(parents=True,exist_ok=False)
    with (private/'HOST_CLAIM').open('x') as f:f.write(str(os.getpid()))
    if Path(guard).resolve().is_relative_to(private.resolve()):raise ValueError('Initial root grant must precede new host directory')
    active=private/'WORKING_ACCESS.json';replace(active,Path(guard).read_bytes())
    store,boundary,contents=setup(cfg,private,active,windows=os.name=='nt',deadline=started+cfg['wall_seconds'])
    from scripts.colab_maintenance_20261021.storage.mainline_access_v4 import export_mainline
    def verify(proof,candidate):
        if (proof.get('parent_id')!=PARENT or proof.get('line')!='mainline' or proof.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or not 0<proof.get('bytes',0)<=4096):raise ValueError('Exact mainline activation proof required')
        # Candidate token must itself read back the proof before host CONFIRM.
        tr=load(Path(cfg['cold'])/'runtime_assets/drive_transport.py','mainline_candidate_read',TRANSPORT_SHA)
        api=tr.DriveAPI(tr.ShortAuth(candidate));raw=io.BytesIO()
        if api.verify_bytes(proof['file_id'],proof['sha256'],proof['bytes'],raw)!=proof['bytes']:raise ValueError('Candidate readback failed')
        value=json.loads(raw.getvalue())
        if value.get('request_id')!=candidate.parent.name or any(value.get(k)!=v for k,v in cfg['context'].items()):raise ValueError('Foreign activation')
    actor=boundary.HostBoundary(contents,cfg['worker_base'],private/'exchange',active,cfg['context'],export_mainline,verify)
    end=started+cfg['wall_seconds']
    while time.monotonic()<end:
        if (private/'STOP').exists():
            stop=private/'STOP_ENVELOPE.json'
            replace(stop,json.dumps(dict(cfg['context'],stop=True)).encode())
            contents.upload(stop,contents.base+'/STOP') # Keep original closeout exchange alive within the same cap.
        try:result=actor.tick()
        except FileNotFoundError:result='WAIT'
        if result=='READY':contents.sequence+=1
        time.sleep(2)
    raise TimeoutError('Host deadline; no automatic reentry')

def supervise_host(config,private,guard):
    """One global nonce claim; network/export stays in exact supervised child."""
    cfg=validate(read(config));root=Path(__file__).resolve().parents[3]
    claims=root/'.runtime/act_eval_suffix_kaggle_20261026/prospective_mainline001/host_claims'
    claims.mkdir(parents=True,exist_ok=True);claim=claims/(cfg['context']['notebook_uuid']+'.json')
    with claim.open('x') as f:
        json.dump(dict(config_sha256=sha(config),private=str(Path(private).resolve()),parent_pid=os.getpid(),automatic_replay=False),f);f.flush();os.fsync(f.fileno())
    command=[sys.executable,'-B','-m',__spec__.name,'host','--config',str(config),'--private',str(private),'--guard',str(guard),'--host-child']
    with claim.with_suffix('.stdout.private').open('xb') as out,claim.with_suffix('.stderr.private').open('xb') as err:
        try:
            child=subprocess.run(command,stdout=out,stderr=err,timeout=cfg['wall_seconds'],check=False)
            result=dict(returncode=child.returncode,timeout=False,scientific_status='UNKNOWN_NOT_A_RELEASE_PROOF')
        except subprocess.TimeoutExpired:result=dict(returncode=None,timeout=True,scientific_status='UNKNOWN_NO_REPLAY')
    with claim.with_suffix('.result.json').open('x') as f:json.dump(result,f)
    if result['returncode']!=0:raise RuntimeError('Host failed or timed out; claim retained')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role',choices=['worker','host']);p.add_argument('--config',required=True)
    p.add_argument('--private');p.add_argument('--guard');p.add_argument('--host-child',action='store_true');p.add_argument('--worker-child',action='store_true');a=p.parse_args()
    cfg=read(a.config)
    if a.role=='host' and cfg.get('local_host_runtime_sha256')!=sha(__file__):raise ValueError('Exact new host source binding required')
    if a.role=='worker':
        if a.worker_child:
            claim=read(Path(cfg['worker_base'])/'PROSPECTIVE_SUPERVISOR.json')
            if claim['pid']!=os.getppid() or claim['config_sha256']!=sha(a.config):raise ValueError('Exact supervisor required')
            worker(cfg)
        else:supervise_worker(a.config)
    elif a.host_child:
        claims=Path(__file__).resolve().parents[3]/'.runtime/act_eval_suffix_kaggle_20261026/prospective_mainline001/host_claims'
        claim=read(claims/(cfg['context']['notebook_uuid']+'.json'))
        if claim['parent_pid']!=os.getppid() or claim['config_sha256']!=sha(a.config) or claim['private']!=str(Path(a.private).resolve()):raise ValueError('Exact supervisor claim required')
        host(cfg,a.private,a.guard)
    else:supervise_host(a.config,a.private,a.guard)
