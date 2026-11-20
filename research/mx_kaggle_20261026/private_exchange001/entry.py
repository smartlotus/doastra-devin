"""One root-submitted mounted007 preparation + original MX execution entry."""
import argparse
import json
import os
import subprocess
import threading
from pathlib import Path
import time
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha
from research.mx_kaggle_20261025 import cloud_prepare
from . import packet,runtime


def validate_settings(cfg):
    for key in ('wall_seconds','publication_seconds','stop_grace_seconds'):
        if type(cfg.get(key)) not in (int,float) or not __import__('math').isfinite(cfg[key]) or cfg[key]<=0:
            raise ValueError('Root must bind finite runtime settings before preparation')
    if cfg['wall_seconds']<=cfg['publication_seconds']+cfg['stop_grace_seconds']:
        raise ValueError('Insufficient runtime reserves')
    profile=cfg['job_profile']
    for key in ('exchange_timeout_seconds','save_reserve_seconds','worst_case_safe_boundary_seconds'):
        if type(profile.get(key)) not in (int,float) or not __import__('math').isfinite(profile[key]) or profile[key]<=0:
            raise ValueError('Original measured access/safe-boundary profile required')
    if cfg['stop_grace_seconds']<profile['worst_case_safe_boundary_seconds']:
        raise ValueError('Original safe-boundary grace required')
    for key in ('initial','checkpoint','episode','save'):
        if not 120<=profile['next_unit_validity_seconds'][key]<=3500:raise ValueError('Measured validity required')
    for key in ('max_output_bytes','min_free_bytes','checkpoint_reserve_bytes'):
        if type(profile['storage'].get(key)) is not int or profile['storage'][key]<=0:raise ValueError('Storage profile required')
    for key in ('preparation','control','run_root','access_path','exchange_base','configuration_directory'):
        Path(cfg[key]).resolve().relative_to(Path('/tmp').resolve())
    Path(cfg['public_result']).resolve().relative_to(Path('/kaggle/working').resolve())
    if any(Path(cfg['run_root']).resolve()==Path(cfg[k]).resolve() or Path(cfg['run_root']).resolve() in Path(cfg[k]).resolve().parents for k in ('control','access_path','exchange_base')):
        raise ValueError('Fresh scientific run must not contain precreated private/control state')
    if not __import__('re').fullmatch('[0-9a-f]{64}',cfg['bootstrap_sha256']):raise ValueError('Exact bootstrap SHA required')


def stage_access(source,expected_sha,target,minimum):
    """Root-selected access-only bootstrap; never export/refresh or log its body."""
    from research.act_time_mix_20261021.formal_v1.access_exchange import credential
    source,target=Path(source),Path(target)
    if sha(source)!=expected_sha:raise ValueError('Exact root-admitted bootstrap bytes required')
    raw=source.read_bytes();credential(raw,expected_sha,len(raw),minimum,time.time())
    target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    if os.name!='nt':os.chmod(target.parent,0o700)
    fd=os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb') as out:out.write(raw);out.flush();os.fsync(out.fileno())
    if sha(target)!=expected_sha:raise ValueError('Mutable bootstrap projection differs')


def setup_grant_budget(cfg,now=None):
    """Read only the caller-selected short grant; reject before spending setup."""
    from research.act_time_mix_20261021.formal_v1.access_exchange import credential
    now=time.time() if now is None else now
    source=Path(cfg['bootstrap_path']);raw=source.read_bytes()
    expiry=credential(raw,cfg['bootstrap_sha256'],len(raw),120,now)
    profile=cfg['job_profile']
    reserve=max(profile['next_unit_validity_seconds']['initial'],profile['save_reserve_seconds']+60)+15
    if expiry-now<cfg['preparation_seconds']+reserve:
        raise TimeoutError('Bootstrap cannot cover frozen setup plus first-unit/save/owned-closeout reserve; no setup')
    return dict(setup_seconds=cfg['preparation_seconds'],remaining_seconds=int(expiry-now),reserved_seconds=reserve)


def prepare_observed(source,cfg,mounts):
    """Observe existing phase files; original controller remains the only writer."""
    done=threading.Event();work=Path(cfg['preparation'])
    def observe():
        seen=set()
        while not done.is_set():
            for phase in ('REBUILD_TRAINING','JOINT_ENVIRONMENT','STAGE_DATA','READ_ORIGINAL_INPUTS'):
                if phase not in seen and (work/('PHASE_'+phase+'.json')).exists():
                    print(json.dumps(dict(mx_setup_phase=phase)),flush=True);seen.add(phase)
            done.wait(.5)
    observer=threading.Thread(target=observe,name='mx-existing-setup-phase-observer',daemon=True)
    observer.start()
    try:return cloud_prepare.execute(source,packet.PLAN,cfg['preparation'],read(mounts),seconds=cfg['preparation_seconds'])
    finally:done.set();observer.join(timeout=1)


def execute(source,manifest_sha,settings,settings_sha,mounts,mounts_sha):
    source,settings,mounts=Path(source),Path(settings),Path(mounts)
    if sha(source/'MX_EXECUTION_PACKET.json')!=manifest_sha or sha(settings)!=settings_sha or sha(mounts)!=mounts_sha:
        raise ValueError('Root-frozen source/settings/mount mapping required')
    cfg=read(settings)
    if cfg['overlay_manifest_sha256']!=manifest_sha:raise ValueError('Settings must bind exact overlay')
    if type(cfg['preparation_seconds']) is not int or not 0<cfg['preparation_seconds']<=1800:
        raise ValueError('Original bounded preparation limit required')
    if type(cfg['provider_wall_seconds']) is not int or cfg['provider_wall_seconds']<cfg['preparation_seconds']+cfg['wall_seconds']+60:
        raise ValueError('Root provider deadline must cover preparation/science/closeout')
    validate_settings(cfg)
    budget=setup_grant_budget(cfg)
    print(json.dumps(dict(mx_setup_phase='START',**budget)),flush=True)
    started=time.monotonic()
    result=prepare_observed(source,cfg,mounts)
    if result['status']!='MX_CLOUD_INPUTS_PREPARED':return dict(status='PREPARATION_INCOMPLETE_NO_SCIENCE',preparation=result)
    if time.monotonic()-started+cfg['wall_seconds']+30>cfg['provider_wall_seconds']:
        raise TimeoutError('Provider remaining window insufficient; no science')
    packet.stage(source,manifest_sha,Path(cfg['preparation'])/'package')
    Path(cfg['access_path']).resolve().relative_to(Path('/tmp').resolve())
    stage_access(cfg['bootstrap_path'],cfg['bootstrap_sha256'],cfg['access_path'],cfg['job_profile']['next_unit_validity_seconds']['initial'])
    configured=packet.configure(settings,settings_sha,cfg['configuration_directory'])
    # Publication uses the restored environment too; do not rely on Kaggle's
    # default interpreter having the original Store's requests/Google imports.
    prepared=Path(cfg['preparation']);package=prepared/'package'
    env=dict(os.environ,**cloud_prepare.environment.CHILD_ENV,PYTHONPATH=str(package))
    command=[str(prepared/'joint_environment/venv/bin/python'),'-B','-m',__package__+'.runtime','supervise',
             '--config',configured['runtime_config'],'--sha256',configured['runtime_sha256']]
    result=subprocess.run(command,cwd=package,env=env,timeout=cfg['wall_seconds']+30)
    final=read(cfg['public_result'])
    if result.returncode not in (0,2):raise RuntimeError('Supervisor failed without ordinary closeout')
    return final


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','manifest-sha256','settings','settings-sha256','mounts','mounts-sha256'):p.add_argument('--'+key,required=True)
    a=p.parse_args()
    try:result=execute(a.source,a.manifest_sha256,a.settings,a.settings_sha256,a.mounts,a.mounts_sha256)
    except BaseException as exc:
        print(json.dumps(dict(mx_entry_status='FAILED_NO_AUTOMATIC_REPLAY',error_type=type(exc).__name__)),flush=True);return 2
    print(json.dumps(dict(mx_entry_status=result['status'],terminal_provider_commit=result.get('terminal_provider_commit',False))),flush=True)
    return 0 if result.get('terminal_provider_commit') and result.get('child_returncode')==0 else 2

if __name__=='__main__':raise SystemExit(main())
