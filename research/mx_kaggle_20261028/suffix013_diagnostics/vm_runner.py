"""One fresh Kaggle MX suffix012 VM: original bootstrap, restore, supervisor.

Only root supplies the admitted public config, grants, resource and relay. No
provider allocation, token mint, retry, training entry or alternate controller.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
try:
    from . import diagnostics as diagnostic
except ImportError:
    import diagnostics as diagnostic

JOURNAL=None


def step(phase,path=None):
    return JOURNAL.step(phase,path) if JOURNAL is not None else nullcontext()


def tracked(mode):
    def decorate(function):
        def invoke(config,digest):
            global JOURNAL
            cfg=check_profile(read(config))
            if sha(config)!=digest:raise ValueError('Frozen diagnostic wrapper configuration differs')
            prior=JOURNAL;JOURNAL=diagnostic.Journal(cfg['home'],HERE,mode)
            try:
                with step('ADMISSION'):
                    return function(config,digest)
            finally:JOURNAL=prior
        return invoke
    return decorate

AUTHORITY = 'USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016'
PLAN = '4a7df23fb3e4cfcbd591a5e5fde445173984ff64fb501161c79c53a9fe82f719'
CONTRACT = 'f6060a1f5ef8c8e87cf36fa34712eb8b056b46e076af1040ef779dcab1cc17dd'
HERE = Path(__file__).resolve().parent
PUBLIC_RESULT = Path('/kaggle/working/MX_SUFFIX013_RESULT.json')
PUBLIC_EVIDENCE = Path('/kaggle/working/MX_SUFFIX013_EVIDENCE.json')


def read(path): return json.loads(Path(path).read_bytes())
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()
def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.flush(); os.fsync(stream.fileno())
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module
def portable(root, name):
    value = PurePosixPath(name)
    if value.is_absolute() or '..' in value.parts or ':' in name or '\\' in name:
        raise ValueError('Portable source member required')
    return Path(root).joinpath(*value.parts)


def reject_secrets(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in {'access_token', 'refresh_token', 'client_secret', 'authorization', 'id_token'}:
                raise ValueError('Credential body forbidden in public profile')
            reject_secrets(item)
    elif isinstance(value, list):
        for item in value: reject_secrets(item)


def check_profile(cfg):
    reject_secrets(cfg)
    if (cfg['schema'] != 'mx.suffix012.kaggle001' or cfg['automatic_replay'] is not False
            or cfg['authorization_source'] != AUTHORITY or cfg['new_optimizer_updates'] != 0
            or cfg['new_evaluation_cases'] != 18 or cfg['provider_allocated'] is not False):
        raise ValueError('Fresh root scope/standing authority required')
    if (not re.fullmatch(r'lotus30/[a-z0-9][a-z0-9-]{1,70}', cfg['kernel_ref'])
            or not re.fullmatch(r'[a-f0-9]{32}', cfg['nonce'])):
        raise ValueError('Exact new root endpoint/nonce required')
    if cfg['endpoint'] != cfg['kernel_ref'] + '@' + cfg['nonce']:
        raise ValueError('Endpoint mismatch')
    home = PurePosixPath(cfg['home'])
    if not home.is_absolute() or home.parts[:2] != ('/', 'tmp') or '..' in home.parts:
        raise ValueError('Fresh private VM /tmp home required')
    phases = cfg['phase_seconds']
    required = {'bootstrap', 'preparation', 'postsetup', 'stage', 'freeze', 'validate',
                'supervisor', 'outer_close', 'evidence'}
    if set(phases) != required or any(type(v) is not int or v <= 0 for v in phases.values()):
        raise ValueError('All phase ceilings must be explicit positive integers')
    if (not 1 <= phases['preparation'] <= 1800 or cfg['restore_seconds'] != 180
            or phases['stage'] < cfg['restore_seconds'] + 60 or phases['outer_close'] < 30
            or type(cfg['total_seconds']) is not int or not 0 < cfg['total_seconds'] <= 9000
            or sum(phases.values()) > cfg['total_seconds']
            or type(cfg['dispatch_seconds']) is not int or not 0 < cfg['dispatch_seconds'] <= 900 - phases['bootstrap']):
        raise ValueError('Root finite outer/phase/restore bounds incompatible')
    s = cfg['supervisor_profile']
    if s != dict(wall_seconds=6040, publication_seconds=600, stop_grace_seconds=600, close_grace_seconds=30):
        raise ValueError('Root suffix012 supervisor budget decision changed')
    if cfg['proposal_wall_seconds'] != 4800 or phases['supervisor'] < s['wall_seconds'] + 40:
        raise ValueError('Original proposal4800 and supervisor6040 plus wrapper close/return reserve required')
    profile = cfg['job_profile']
    if (profile['save_reserve_seconds'] != 180 or profile['exchange_timeout_seconds'] != 120
            or profile['worst_case_safe_boundary_seconds'] != 600
            or profile['next_unit_validity_seconds'] != dict.fromkeys(('initial','checkpoint','episode','save'), 2700)):
        raise ValueError('Actual original operational/host profile required')
    if any(type(profile['storage'][k]) is not int or profile['storage'][k] <= 0
           for k in ('max_output_bytes', 'min_free_bytes', 'checkpoint_reserve_bytes')):
        raise ValueError('Root explicit storage ceilings required')
    if cfg['host_relay_required'] is not True or not re.fullmatch('[a-f0-9]{64}', cfg['host_template_sha256']):
        raise ValueError('Root sole relay template binding required')
    logical=PurePosixPath(cfg['logical_base'])
    if not logical.is_absolute() or '..' in logical.parts or cfg['nonce'] not in logical.parts:
        raise ValueError('Fresh root mailbox path must contain exact nonce')
    if set(cfg['mounts']) != {'training_tree','native_archive','data_archive','descriptor','checkpoint','backbone'}:
        raise ValueError('Original six inputs required')
    return cfg


def verify_code(cfg):
    manifest = read(HERE / 'SOURCE_MANIFEST.json')
    if sha(HERE / 'SOURCE_MANIFEST.json') != cfg['source_manifest_sha256']:
        raise ValueError('Frozen source manifest differs')
    for name, row in manifest['files'].items():
        target = portable(HERE, name)
        if target.is_symlink() or sha(target) != row['sha256'] or target.stat().st_size != row['bytes']:
            raise ValueError('Frozen source member differs')


def safe_tail(path, limit=8192):
    """Keep only JSON notices/error class lines; never export arbitrary log text."""
    path = Path(path)
    if not path.exists(): return []
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - limit)); raw = stream.read(limit)
    accepted = []
    for line in raw.splitlines():
        try: row = json.loads(line)
        except (ValueError, UnicodeError): continue
        if not isinstance(row, dict): continue
        allowed = {k: row[k] for k in ('mx_setup_phase','mx_launch_status','mx_terminal_status',
                    'terminal_provider_commit','phase','returncode','error_type') if k in row}
        # Only short scalar values; nested bodies and exception messages excluded.
        clean = {k: v for k,v in allowed.items() if type(v) in (str,int,bool,float)
                 and len(str(v)) <= 128 and not re.search(r'ya29\.|Bearer |access_token|refresh_token', str(v), re.I)}
        if clean: accepted.append(clean)
    return accepted[-32:]


def collect(cfg, final):
    evidence=diagnostic.collect(cfg['home'],safe_tail)
    write(PUBLIC_EVIDENCE, evidence)
    final['evidence_sha256'] = sha(PUBLIC_EVIDENCE)


def bootstrap(cfg, home, end):
    """Same indexed CPython deb/venv/ensurepip/OSMesa approach as old wrapper."""
    source = home / 'bundle/package'; sys.path.insert(0, str(source))
    from research.mx_kaggle_20261025 import bounded
    until = min(end, time.monotonic() + cfg['phase_seconds']['bootstrap'])
    count = 0
    def command(argv, env=None):
        nonlocal count
        count += 1
        result = bounded.run(list(map(str, argv)), home / 'bootstrap' / str(count),
            cwd=home, env=env or dict(os.environ), seconds=max(.001, until-time.monotonic()),
            grace=10, stop=home/'BOOTSTRAP_STOP')
        if (result['status'] != 'PREPARATION_EXITED' or result['returncode'] != 0
                or result['group_closed'] is not True or time.monotonic() >= until):
            raise RuntimeError('Indexed CPython bootstrap failed or timed out')
    runtime = home / 'runtime'; runtime.mkdir()
    for name, row in cfg['python_files'].items():
        path = portable(cfg['python_mount'], name)
        if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('Original indexed CPython bytes differ')
        if name.endswith('.deb'): command(['dpkg-deb','--extract',path,runtime])
    env = dict(os.environ, LD_LIBRARY_PATH=str(runtime/'usr/lib/x86_64-linux-gnu')+':'+os.environ.get('LD_LIBRARY_PATH',''),
               PYTHONHOME=str(runtime/'usr'), PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
    command([runtime/'usr/bin/python3.13','-m','venv','--without-pip',home/'bootstrap_venv'],env)
    env.pop('PYTHONHOME'); python = home/'bootstrap_venv/bin/python'
    command([python,'-m','ensurepip'],env)
    import ctypes.util
    if ctypes.util.find_library('OSMesa') is None:
        command(['apt-get','update','-qq'])
        command(['apt-get','install','-y','--no-install-recommends','libosmesa6'])
    if ctypes.util.find_library('OSMesa') is None: raise ValueError('Original OSMesa unavailable')
    env['PYTHONPATH'] = str(source)
    return python, env


def bounded_phase(argv, log, *, cwd, env, seconds, stop, relay=False):
    """Reuse original retained subreaper/closeout and post-upload-only relay."""
    old = load(HERE/'legacy_owned.py', 'mx012_legacy_owned')
    # Same original adapter argv under one diagnostic boundary. No retry,
    # deadline, supervisor or scientific operation changes.
    if len(argv)>3 and Path(argv[2])==HERE/'adapter.py' and argv[3] in ('stage','freeze'):
        home=Path(log).parent
        argv=[argv[0],'-B',str(HERE/'diagnostics.py'),'--adapter',str(HERE/'adapter.py'),
              '--sha256',sha(HERE/'adapter.py'),'--home',str(home),'--source',str(HERE),
              '--phase',argv[3].upper(),'--',*argv[3:]]
    elif len(argv)>3 and Path(log).stem in ('validate','supervise'):
        phase='VALIDATE' if Path(log).stem=='validate' else 'SUPERVISE'
        argv=[argv[0],'-B',str(HERE/'diagnostics.py'),'--script',str(argv[2]),
              '--sha256',sha(argv[2]),'--home',str(Path(log).parent),'--source',str(HERE),
              '--phase',phase,'--',*argv[3:]]
    return old.owned_run(argv, Path(log).with_suffix('.control'), cwd=cwd, env=env,
                         deadline=time.monotonic()+seconds, stop=stop, drain_seconds=0, close_reserve=15)


@tracked('prepare')
def prepare(config, digest):
    cfg = check_profile(read(config))
    if sha(config) != digest: raise ValueError('Frozen wrapper config differs')
    verify_code(cfg)
    home=Path(cfg['home']); source=home/'bundle/package'
    sys.path.insert(0,str(source))
    from research.mx_kaggle_20261025 import cloud_prepare, environment
    with step('PREPARATION',home/'preparation/CLOUD_PREPARATION_FINAL.json'):
        result = cloud_prepare.execute(source, PLAN, home/'preparation', cfg['mounts'],
                                      seconds=cfg['phase_seconds']['preparation'])
    if result['status'] != 'MX_CLOUD_INPUTS_PREPARED': raise RuntimeError('Original preparation incomplete')
    python=home/'preparation/joint_environment/venv/bin/python'
    env=dict(os.environ, **environment.CHILD_ENV, PYTHONPATH=str(source))
    # Retained outer owner remains alive through setup and every science phase.
    argv=[str(python),'-B',str(HERE/'vm_runner.py'),'--after-setup',str(config),'--sha256',digest]
    with step('CONTINUATION') as executed:
        completed=subprocess.run(argv,cwd=source,env=env,check=False,
                                 timeout=sum(cfg['phase_seconds'][k] for k in
                                             ('postsetup','stage','freeze','validate','supervisor'))+15)
        executed['returncode']=completed.returncode
    return diagnostic.child_result(home,JOURNAL,completed.returncode)


def postsetup_access(cfg, home, source):
    from research.mx_kaggle_20261026.private_exchange001.entry import stage_access
    from research.mx_kaggle_20261026.private_exchange001.binding import MailboxBoundaryAccess
    from research.mx_kaggle_20261026.private_exchange001.mailbox import MXDriveContents
    tr=load(source/'MX_DRIVE_TRANSPORT.py','mx012_postsetup_transport')
    active=home/'private/access.json'
    stage_access(cfg['bootstrap_path'],cfg['bootstrap_sha256'],active,420)
    auth=tr.ShortAuth(active);store=tr.Store(tr.DriveAPI(auth),private=home/'postsetup_private/store')
    namespace=read(source/'MX_NAMESPACE.json');store.bind_namespace(namespace,'mx01')
    values=dict(cfg['job_profile'], access_path=str(active),exchange_base=str(home/'private/exchange'),
                endpoint=cfg['endpoint'],contract_sha256=CONTRACT)
    mailbox=MXDriveContents(store,cfg['logical_base'],cfg['actual_boot_id'])
    access=MailboxBoundaryAccess(values,home/'postsetup',auth,store,mailbox=mailbox)
    (home/'postsetup').mkdir(exist_ok=False)
    from mx_io_common import bounded
    with bounded(cfg['phase_seconds']['postsetup']):
        result=access.boundary('initial','POSTSETUP')
    write(home/'POSTSETUP.json',dict(status=result['status'],active_sha256=sha(active)))
    return active


@tracked('after_setup')
def after_setup(config,digest):
    cfg=check_profile(read(config))
    if sha(config)!=digest:raise ValueError('Frozen configuration differs')
    verify_code(cfg);home=Path(cfg['home']);source=home/'bundle/package'
    sys.path.insert(0,str(source));adapter=load(HERE/'adapter.py','mx012_stable_adapter')
    with step('POSTSETUP',home/'POSTSETUP.json'):
        active=postsetup_access(cfg,home,source)
    stage=dict(schema='mx.suffix011.stage001',automatic_replay=False,bundle=str(home/'bundle'),
               preparation=str(home/'preparation'),restore_root=str(home/'restored'),training=str(home/'training'),
               output=str(home/'stage'),transport_path=str(HERE/'drive_transport_models_v2.py'),
               slot=dict(path=str(active),sha256=sha(active)),restore_seconds=cfg['restore_seconds'])
    stage_path=home/'STAGE.json';write(stage_path,stage)
    # The stable adapter owns its180s restore alarm; the parent retains the
    # complete stage ceiling including materialization/copy/hash.
    stage_env=dict(os.environ,PYTHONPATH=str(source))
    with step('STAGE',home/'stage/SUPERVISOR_INPUTS.json'):
        bounded_phase([sys.executable,'-B',str(HERE/'adapter.py'),'stage','--config',str(stage_path),'--sha256',sha(stage_path)],
                      home/'stage_driver.log',cwd=source,env=stage_env,seconds=cfg['phase_seconds']['stage'],stop=home/'STAGE_STOP')
        staged=read(home/'stage/SUPERVISOR_INPUTS.json');assessment=read(staged['assessment']['path'])
    job=dict(cfg['job_profile'],package_root=staged['source_root'],contract_path='MX_CONTRACT.json',
             contract_sha256=CONTRACT,run_root=str(home/'run'),access_path=str(active),
             exchange_base=str(home/'private/exchange'),endpoint=cfg['endpoint'],resume=False,
             namespace=read(source/'MX_NAMESPACE.json'),transport_path=str(Path(staged['source_root'])/'MX_DRIVE_TRANSPORT.py'),
             transport_sha256=adapter.TRANSPORT_SHA)
    proposal=dict(endpoint=cfg['endpoint'],contract_sha256=CONTRACT,raw_ledger_gap_preserved=True,
                  units=assessment['prospective_units'],new_native_caps=assessment['native_residual_derived'],
                  inherited_native_charged_derived=assessment['native_charged_derived'],
                  inherited_elapsed_upper_s=assessment['conservative_cumulative_eval_elapsed_upper_s'],
                  wall_seconds=cfg['proposal_wall_seconds'])
    supervisor=dict(cfg['supervisor_profile'],run_root=str(home/'run'),publication_root=str(home/'publication'),
                    boot_id=cfg['actual_boot_id'],logical_base=cfg['logical_base'])
    fields=home/'ROOT_FIELDS.json';write(fields,dict(job=job,proposal=proposal,supervisor=supervisor))
    with step('FREEZE',home/'freeze/FREEZE.json'):
        bounded_phase([sys.executable,'-B',str(HERE/'adapter.py'),'freeze','--inputs',str(home/'stage/SUPERVISOR_INPUTS.json'),
                       '--root-fields',str(fields),'--sha256',sha(fields),'--output',str(home/'freeze')],home/'freeze_driver.log',
                      cwd=source,env=stage_env,seconds=cfg['phase_seconds']['freeze'],stop=home/'FREEZE_STOP')
        frozen=read(home/'freeze/FREEZE.json');package=Path(staged['source_root'])
    from research.mx_kaggle_20261025.environment import CHILD_ENV
    env=dict(os.environ,**CHILD_ENV,PYTHONPATH=str(package))
    with step('VALIDATE'):
        bounded_phase(frozen['validate_argv'],home/'validate.log',cwd=package,env=env,
                      seconds=cfg['phase_seconds']['validate'],stop=home/'VALIDATE_STOP')
    error=None
    try:
        with step('SUPERVISE'):
            bounded_phase(frozen['supervise_argv'],home/'supervise.log',cwd=package,env=env,
                          seconds=cfg['phase_seconds']['supervisor'],stop=home/'run/STOP',relay=True)
    except BaseException as exc:error=type(exc).__name__
    terminal=read(home/'publication/RESULT.json') if (home/'publication/RESULT.json').exists() else {}
    value=dict(status=terminal.get('status','FAILED_NO_REPLAY'),execution_status=terminal.get('execution_status','UNKNOWN'),
               terminal_provider_commit=terminal.get('terminal_provider_commit',False),provider_release_verified=False,
               automatic_replay=False,error_type=error,new_optimizer_updates=0)
    # Preserve only genuine output references for root's independent readback.
    for key in ('provider','archive','child_exit'):
        if key in terminal:value[key]=terminal[key]
    write(home/'PIPELINE_RESULT.json',value)
    return value


def run(config,digest):
    global JOURNAL
    final=dict(status='FAILED_NO_REPLAY',automatic_replay=False,terminal_provider_commit=False,
               provider_release_verified=False,new_optimizer_updates=0,phase='ADMISSION')
    cfg=None
    try:
        if sha(config)!=digest:raise ValueError('Root frozen launch configuration required')
        cfg=check_profile(read(config));verify_code(cfg)
        if sys.platform!='linux':raise RuntimeError('Kaggle Linux required')
        now=time.time()
        if now>cfg['dispatch_deadline_epoch'] or now+sum(cfg['phase_seconds'].values())>cfg['not_after_epoch']:
            raise TimeoutError('Frozen dispatch/complete pipeline window exhausted')
        if cfg['bootstrap_expires_at_epoch']<now+cfg['phase_seconds']['bootstrap']+cfg['phase_seconds']['preparation']+420:
            raise TimeoutError('Grant cannot survive original setup and closed-boundary renewal')
        if sha(cfg['bootstrap_path'])!=cfg['bootstrap_sha256']:raise ValueError('Root admitted slot differs')
        home=Path(cfg['home']);home.mkdir(mode=0o700,parents=True,exist_ok=False);os.umask(0o077)
        JOURNAL=diagnostic.Journal(home,HERE,'run')
        end=time.monotonic()+min(cfg['total_seconds'],cfg['not_after_epoch']-now)
        boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        print(json.dumps(dict(mx_boot=dict(boot_id=boot,endpoint=cfg['endpoint'],nonce=cfg['nonce'],
                         provider_deadline_epoch=cfg['not_after_epoch']))),flush=True)
        final['phase']='UNPACK';adapter=load(HERE/'adapter.py','mx012_adapter')
        with step('UNPACK',HERE/'MX_SUFFIX010_PREPARATION.bin'):
            adapter.unpack(HERE/'MX_SUFFIX010_PREPARATION.bin',home/'bundle')
        final['phase']='BOOTSTRAP'
        with step('BOOTSTRAP'):
            python,env=bootstrap(cfg,home,end)
        live=dict(cfg,actual_boot_id=boot);livepath=home/'LIVE_CONFIG.json';write(livepath,live)
        final['phase']='OWNED_PIPELINE';old=load(HERE/'legacy_owned.py','mx012_legacy_owner')
        outer_error=None
        try:
            with step('OWNED_PIPELINE'):
                old.owned_run([str(python),'-B',str(HERE/'vm_runner.py'),'--prepare',str(livepath),'--sha256',sha(livepath)],
                    home/'owned_pipeline',cwd=home,env=env,deadline=end-cfg['phase_seconds']['evidence'],
                    stop=home/'run/STOP',drain_seconds=cfg['supervisor_profile']['stop_grace_seconds'],
                    close_reserve=cfg['phase_seconds']['outer_close'])
        except BaseException as exc:outer_error=type(exc).__name__
        if (home/'PIPELINE_RESULT.json').exists():
            final.update(read(home/'PIPELINE_RESULT.json'))
        closed=read(home/'owned_pipeline/GROUP_CLOSED.json') if (home/'owned_pipeline/GROUP_CLOSED.json').exists() else {}
        final['wrapper_execution_closed']=(closed.get('live_group_members')==[]
            and closed.get('reason')=='command_exit' and not closed.get('forced',True)
            and not closed.get('orphaned_at_command_exit',True))
        if outer_error is not None:
            final['wrapper_error_type']=outer_error
            final['status']='FAILED_WRAPPER_REQUIRES_ROOT_RECONCILIATION'
        elif not final['wrapper_execution_closed']:
            final['status']='UNKNOWN_WRAPPER_CLOSEOUT_NO_REPLAY'
        final['phase']='TERMINAL'
    except BaseException as exc:
        final['error_type']=type(exc).__name__
        paths=diagnostic.Paths(cfg['home'] if cfg is not None else PUBLIC_RESULT.parent,HERE)
        paths.add(config,'CONFIG/CONFIG.json')
        final['primary_failure']=dict(mode='run',phase=final['phase'],**diagnostic.error(exc,paths))
    finally:
        if cfg is not None:
            home=Path(cfg['home'])
            primary=diagnostic.first_failure(home)
            if primary is not None:final['primary_failure']=primary
            try:collect(cfg,final)
            except BaseException as exc:final['evidence_error_type']=type(exc).__name__
        write(PUBLIC_RESULT,final)
        JOURNAL=None
        print(json.dumps(dict(mx_launch_status=final['status'],terminal_provider_commit=final['terminal_provider_commit'])),flush=True)
    return final


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare');p.add_argument('--after-setup');p.add_argument('--config')
    p.add_argument('--sha256',required=True);a=p.parse_args()
    try:
        value=prepare(a.prepare,a.sha256) if a.prepare else after_setup(a.after_setup,a.sha256) if a.after_setup else run(a.config,a.sha256)
    except BaseException as exc:
        print(json.dumps(dict(error_type=type(exc).__name__)),flush=True);return 2
    return 0 if (value.get('terminal_provider_commit') and value.get('execution_status')=='COMPLETED'
                 and (a.config is None or value.get('wrapper_execution_closed') is True)
                 and not value.get('wrapper_error_type')) else 2


if __name__=='__main__':raise SystemExit(main())
