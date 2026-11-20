"""Explicit prospective qualification -> original36, one Linux boot/model."""
import argparse
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import signal
import sys
import time

from research.act_time_20261021.formal_contract import read,file_sha,digest,units
from research.act_time_20261021.formal_ledger import durable_new
from research.act_time_20261021.formal_evaluate import preflight
from research.act_time_20261021.formal_access import credential,validate_identity
from research.act_time_20261021.formal_job import archive_evidence
from research.act_time_kaggle_20261026.prepare import EXPECTED_PYTHON,CONTRACT_ID
from research.act_time_kaggle_20261026.revision003.boundary_mailbox import DriveContents,require_bound_store
from research.act_time_kaggle_20261026.revision003.closed_boundary_publisher import ClosedBoundaryPublisher
from research.act_time_kaggle_20261026.revision005.probe import SlowMailboxWorker,load_transport,verify_namespace_owner,PARENT
from .session import Session

PLAN_ID='ACTTIME-KAGGLE-PROSPECTIVE-QUALIFICATION-20261026-001'


def boot():return hashlib.sha256(Path('/proc/sys/kernel/random/boot_id').read_bytes()).hexdigest()


def validate(cfg):
    validate_identity(cfg['identity'])
    if (cfg.get('schema')!='acttime.prospective006.v1' or cfg.get('plan_id')!=PLAN_ID
            or cfg.get('contract_identity')!=CONTRACT_ID or cfg.get('retry') is not False
            or cfg.get('unit_seconds')!=840 or cfg.get('required_seconds')!=1200
            or type(cfg.get('wall_seconds')) is not int or not 300<=cfg['wall_seconds']<=43200
            or cfg['identity']['notebook_uuid']!=cfg['nonce']
            or cfg['identity']['endpoint']!=cfg['kernel_ref']+'/version/1'
            or cfg['kernel_ref']!='lotus30/acttime-prospective006'
            or cfg.get('historical_loads_preserved')!=2):
        raise ValueError('Frozen new prospective runtime differs')
    for key in ('package_root','private_root','output'):
        path=PurePosixPath(cfg[key])
        if not path.is_absolute() or '..' in path.parts or path.parts[1]!='tmp':
            raise ValueError('Private/scientific live roots must be explicit /tmp paths')
    paths=[PurePosixPath(cfg[k]) for k in ('private_root','output')]
    if paths[0]==paths[1] or paths[0] in paths[1].parents or paths[1] in paths[0].parents:
        raise ValueError('Science archive must be disjoint from credentials')
    if len(cfg.get('units',[]))!=36 or len(cfg.get('bootstrap_sha256',''))!=64:
        raise ValueError('Exact36 sequence/bootstrap hash required')
    evidence=cfg.get('provider_cap_evidence')
    if not isinstance(evidence,dict) or set(evidence)!={'path','sha256'} or len(evidence['sha256'])!=64:
        raise ValueError('Root actual provider-cap evidence hash required')


class Deadline:
    def __init__(self,total):
        previous=signal.getitimer(signal.ITIMER_REAL)[0]
        self.end=time.monotonic()+min(total,previous or total)
        self.current_end=self.end
    def arm(self,cap=None):
        left=self.end-time.monotonic()
        if left<=0:raise TimeoutError('Original outer deadline exhausted')
        self.current_end=min(self.end,time.monotonic()+cap) if cap else self.end
        self.rearm_remaining()
    def rearm_remaining(self):
        # SIGALRM is one-shot: never infer remaining budget from a zero timer.
        left=min(self.end,self.current_end)-time.monotonic()
        if left<=0:raise TimeoutError('Active deadline exhausted; no provider I/O')
        signal.setitimer(signal.ITIMER_REAL,left)


def remaining_persistence(deadline,operation):
    """No operation after either active deadline; never renew a consumed cap."""
    deadline.rearm_remaining()
    return operation()


class TimedPublisher(ClosedBoundaryPublisher):
    def __init__(self,store,prefix,actor,deadline):
        super().__init__(store,prefix,actor);self.deadline=deadline
        def closed_boundary(unit):
            # Called before next Ledger.open, after prior COMMIT and Native.close.
            self.deadline.arm()
            return actor.boundary(unit)
        self.boundary=closed_boundary


def admit_environment(config_path):
    """Root-invoked same-boot inventory; no model/renderer/native construction."""
    cfg=read(config_path);validate(cfg)
    if sys.platform!='linux' or sys.version!=EXPECTED_PYTHON:raise ValueError('Exact Linux Python required')
    contract=preflight(Path(cfg['package_root'])/cfg['contract_path'],Path(cfg['package_root']))
    if digest(contract)!=CONTRACT_ID:raise ValueError('Original contract differs')
    cap=cfg['provider_cap_evidence']
    if file_sha(cap['path'])!=cap['sha256']:raise ValueError('Root provider-cap receipt differs')
    proof=read(cap['path'])
    if (proof.get('kernel_ref')!=cfg['kernel_ref'] or proof.get('provider_verified') is not True
            or proof.get('max_session_timeout_seconds',0)<cfg['wall_seconds']):
        raise ValueError('Root must verify actual supported provider session cap')
    import importlib.metadata as md
    if md.version('lerobot')!='0.4.4' or md.version('mujoco')!='3.3.7':
        raise ValueError('Original training/native dependencies absent')
    import torch
    if not torch.cuda.is_available():raise ValueError('Actual CUDA unavailable')
    value=dict(boot_id=boot(),python=sys.version,gpu_name=torch.cuda.get_device_name(0),
        package_preflight=True,provider_session_cap_seconds=proof['max_session_timeout_seconds'],
        provider_cap_evidence_sha256=cap['sha256'],model_calls=0,native_calls=0,
        status='SAME_BOOT_IMPORT_AND_GPU_INVENTORY_NOT_NATIVE_QUALIFICATION')
    target=Path(cfg['environment_admission'])
    if target.parts[1]!='tmp':raise ValueError('Explicit private /tmp environment evidence required')
    durable_new(target,value);return value


def run(config_path):
    cfg=read(config_path);validate(cfg)
    if sys.platform!='linux' or sys.version!=EXPECTED_PYTHON:
        raise ValueError('Exact recovered Linux Python required')
    root=Path(cfg['package_root']);contract_path=root/cfg['contract_path']
    contract=preflight(contract_path,root)
    if digest(contract)!=CONTRACT_ID or file_sha(contract_path)!=cfg['identity']['contract_sha256']:
        raise ValueError('Original contract bytes differ')
    if cfg['units']!=units(contract):raise ValueError('Frozen original unit order differs')
    for name,sha in cfg['overlay_hashes'].items():
        if file_sha(Path(__file__).resolve().parents[3]/name)!=sha:raise ValueError('Overlay changed')
    # Same original local runner environment, before CUDA/renderer imports.
    os.environ.update(HF_HUB_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                      MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',
                      OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    # Import/check CUDA only in explicitly launched scientific worker, never local preparation.
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Actual CUDA unavailable; no load')
    actual_boot=boot()
    admission=read(cfg['environment_admission'])
    cap=cfg['provider_cap_evidence']
    if file_sha(cap['path'])!=cap['sha256']:raise ValueError('Provider cap evidence differs')
    capability=read(cap['path'])
    if (capability.get('kernel_ref')!=cfg['kernel_ref'] or capability.get('provider_verified') is not True
            or capability.get('max_session_timeout_seconds',0)<cfg['wall_seconds']):
        raise ValueError('Actual provider-supported cap not bound')
    if (admission.get('boot_id')!=actual_boot or admission.get('python')!=EXPECTED_PYTHON
            or admission.get('gpu_name')!=torch.cuda.get_device_name(0)
            or admission.get('package_preflight') is not True
            or admission.get('provider_session_cap_seconds',0)<cfg['wall_seconds']):
        raise ValueError('Actual same-boot environment/provider admission missing')
    private=Path(cfg['private_root']);output=Path(cfg['output'])
    if private.exists() or output.exists():raise FileExistsError('One boot execution identity; no restart')
    os.umask(0o077);private.mkdir(parents=True,mode=0o700);output.mkdir(parents=True,mode=0o700)
    def expired(signum,frame):raise TimeoutError('Bounded science deadline; preserve UNKNOWN')
    signal.signal(signal.SIGALRM,expired);deadline=Deadline(cfg['wall_seconds']);deadline.arm()
    initial=private/'bootstrap.json';source=Path(cfg['access_input'])
    credential(source,cfg['bootstrap_sha256'],time.time()+420)
    with initial.open('xb') as f:f.write(source.read_bytes())
    tr=load_transport(root/'drive_transport.py');auth=tr.ShortAuth(initial);api=tr.DriveAPI(auth)
    namespace=read(root/'NAMESPACE.json');verify_namespace_owner(api,namespace)
    store=tr.Store(api,private/'store');store.bind_namespace(namespace,'act_time')
    exchange=private/'exchange';exchange.mkdir(mode=0o700)
    mailbox=DriveContents(store,cfg['logical_base'],cfg['nonce'],PARENT)
    def probe(rid):
        require_bound_store(store,PARENT)
        path=private/'probes'/(rid+'.json');durable_new(path,dict(cfg['identity'],request_id=rid))
        return store.put(path,'act_time','prospective006-probe-'+cfg['nonce']+'-'+rid,file_sha(path),path.stat().st_size)
    actor=SlowMailboxWorker(exchange,cfg['identity'],auth,probe,mailbox=mailbox,required_seconds=1200,wait_seconds=180)
    publisher=TimedPublisher(store,PLAN_ID,actor,deadline)
    session=Session(root,contract_path,output,Path(cfg['plan_path']),actual_boot,publisher,boot)
    result=None
    try:
        qualification=session.qualify()
        summary=session.evaluate(before_unit=lambda unit:deadline.arm(840))
        deadline.arm()  # evaluate returned after final native.close; closed boundary.
        from research.act_time_20261021.formal_audit import audit
        audited=audit(output/'formal',contract)
        result=dict(status='FORMAL36_COMPLETE' if audited['scientific_complete'] else 'STOPPED_CLOSED_BOUNDARY',
                    boot_id=actual_boot,nonce=cfg['nonce'],audit=audited,historical_loads_preserved=2,
                    qualification_plan=PLAN_ID,model_loads=qualification['model_counts'],optimizer_updates=0)
    except BaseException as exc:
        result=dict(status='FAILED_OR_UNKNOWN_NO_REPLAY',error_type=type(exc).__name__,
                    boot_id=actual_boot,nonce=cfg['nonce'],snapshot=session.snapshot())
    finally:
        # No boundary/refresh here: UNKNOWN OPEN cannot claim unit_open=false.
        # Best-effort persistence spends only remaining original grant/deadline.
        if result is None:result=dict(status='FAILED_UNKNOWN_NO_REPLAY',nonce=cfg['nonce'])
        durable_new(output/'RESULT.json',result)
        try:
            def persist():
                archive=output.parent/(output.name+'-final.tar');archive_evidence(output,archive)
                deadline.rearm_remaining()
                result['archive']=publisher.put(archive,'final-'+cfg['nonce'])
                terminal=private/'TERMINAL.json';durable_new(terminal,result)
                deadline.rearm_remaining()
                mailbox.upload(terminal,mailbox.base+'/TERMINAL.json')
            remaining_persistence(deadline,persist)
        except BaseException as exc:result['persistence_error_type']=type(exc).__name__
        # Only sanitized summary is eligible for automatic Kaggle output.
        target=Path('/kaggle/working/ACTTIME_PROSPECTIVE006_RESULT.json')
        durable_new(target,result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True)
    p.add_argument('--admit-environment-only',action='store_true')
    args=p.parse_args()
    if args.admit_environment_only:admit_environment(args.config)
    else:run(args.config)
