"""Single MX Kaggle job wiring; provider allocation belongs to root."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import subprocess
import sys
import tarfile
import time

PACKET_SHA='3eac9bbb59bc44f7888a632661d2fe35b2c13d947961e9438f4968a0aaa80fd9'
MANIFEST='7f5c403dd1ab9d83b4554faf284338bcdc72315e6608618f43cbda2d9883dab8'
CONTINUATION='3937dd62b8f3741bc8a49f1fbac1b12874d9ed7ec681776e47ac45c82bfc6c9e'
REVISION='9f7cfbdb03b84b126f6d3b57cc80c264957ffd645e778b4a3166c298935608c8'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_bytes())


def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f);f.flush();os.fsync(f.fileno())


def load(path,name,expected):
    if sha(path)!=expected:raise ValueError('Exact prospective source required')
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def inside(root,name):
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name:raise ValueError('Unsafe original source member')
    return Path(root).joinpath(*p.parts)


def stage_source(archive,target):
    if sha(archive)!=PACKET_SHA:raise ValueError('Exact packet010 required')
    target=Path(target);target.mkdir(mode=0o700)
    with tarfile.open(archive) as t:
        for member in t:
            if not member.isfile():raise ValueError('Only packet regular files accepted')
            path=inside(target,member.name);path.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(member) as src,path.open('xb') as out:shutil.copyfileobj(src,out)
    if sha(target/'MX_EXECUTION_PACKET.json')!=MANIFEST:raise ValueError('Packet manifest differs')


def refresh_after_setup(cfg,source,home,boot,endpoint):
    """Original closed-boundary protocol only; no new token delivery service."""
    from research.mx_kaggle_20261026.private_exchange001.entry import stage_access
    from research.mx_kaggle_20261026.private_exchange001.binding import MailboxBoundaryAccess
    from research.mx_kaggle_20261026.private_exchange001.mailbox import MXDriveContents
    from research.mx_kaggle_20261026.private_exchange001.runtime import CONTRACT,TRANSPORT
    tr=load(source/'MX_DRIVE_TRANSPORT.py','mx_launch004_transport',TRANSPORT)
    work=home/'postsetup_access';work.mkdir(mode=0o700)
    active=work/'private/access.json'
    stage_access(cfg['bootstrap_path'],cfg['bootstrap_sha256'],active,420)
    auth=tr.ShortAuth(active);store=tr.Store(tr.DriveAPI(auth),private=work/'store')
    store.bind_namespace(read(source/'MX_NAMESPACE.json'),'mx01')
    mailbox=MXDriveContents(store,cfg['logical_base'],boot)
    values=dict(access_path=str(active),exchange_base=str(work/'exchange'),endpoint=endpoint,
        contract_sha256=CONTRACT,save_reserve_seconds=180,exchange_timeout_seconds=120,
        next_unit_validity_seconds=dict.fromkeys(('initial','checkpoint','episode','save'),2700))
    access=MailboxBoundaryAccess(values,work,auth,store,mailbox=mailbox)
    result=access.boundary('initial','POSTSETUP')
    # Current access may be sufficient; never call that a refresh.
    write(work/'RESULT.json',dict(status=result['status'],active_sha256=sha(active)))
    return active


def run(config):
    cfg=read(config);home=Path(cfg['home']);source=home/'source'
    if time.time()+2460>=cfg['provider_deadline_epoch']:raise TimeoutError('No remaining formal window')
    sys.path.insert(0,str(source))
    previous=load(cfg['continuation_entry'],'mx_continuation002',CONTINUATION)
    revision=load(cfg['revision_entry'],'mx_continuation003',REVISION)
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    # This is a root-selected exact task reference, not a guessed kernel numeric ID.
    endpoint=cfg['kernel_ref']+'@'+cfg['nonce']
    print(json.dumps(dict(mx_boot=dict(boot_id=boot,endpoint=endpoint,nonce=cfg['nonce'],
        provider_deadline_epoch=cfg['provider_deadline_epoch']))),flush=True)
    mounts=home/'MOUNTS.json';write(mounts,cfg['mounts'])
    admission=home/'ADMISSION.json'
    write(admission,dict(schema='mx.preparation-continuation002',entry_sha256=CONTINUATION,
        source=str(source),manifest_sha256=MANIFEST,mounts=str(mounts),mounts_sha256=sha(mounts),
        preparation=str(home/'preparation'),control=str(home/'preparation_continuation'),
        preparation_seconds=1800,provider_deadline_epoch=cfg['provider_deadline_epoch'],
        boot_id=boot,endpoint=endpoint,owner_nonce=cfg['nonce']))
    accepted=previous.setup(admission,sha(admission))
    if accepted['status']!='MX_EXACT_PREPARATION_ACCEPTED_NO_SCIENCE':return accepted
    # Original transport dependencies are in the now-restored venv. Reenter this
    # wiring there; do not import them in the minimal interpreter before setup.
    command=[str(home/'preparation/joint_environment/venv/bin/python'),'-B',str(Path(__file__).resolve()),
             '--after-setup',str(config)]
    env=dict(os.environ,PYTHONPATH=str(source))
    subprocess.run(command,env=env,check=True,timeout=max(1,cfg['provider_deadline_epoch']-time.time()-30))
    return read(home/'AFTER_SETUP_RESULT.json')


def after_setup(config):
    cfg=read(config);home=Path(cfg['home']);source=home/'source';sys.path.insert(0,str(source))
    admission=home/'ADMISSION.json';a=read(admission)
    accepted=home/'preparation_continuation/ACCEPTED_PREPARATION.json'
    active=refresh_after_setup(cfg,source,home,a['boot_id'],a['endpoint'])
    revision=load(cfg['revision_entry'],'mx_continuation003',REVISION)
    settings=dict(cfg['settings_template'],provider_deadline_epoch=cfg['provider_deadline_epoch'],preparation=a['preparation'],endpoint=a['endpoint'],boot_id=a['boot_id'],
        overlay_manifest_sha256=MANIFEST,logical_base=cfg['logical_base'],bootstrap_path=str(active),bootstrap_sha256=sha(active))
    template=home/'SETTINGS_INPUT.json';write(template,settings)
    settings_path=home/'SETTINGS_OPERATIONAL003.json'
    frozen=revision.compile_settings(template,sha(template),settings_path)
    result=revision.continue_prepared(cfg['continuation_entry'],admission,sha(admission),sha(accepted),
                                     settings_path,frozen['settings_sha256'])
    write(home/'AFTER_SETUP_RESULT.json',result);return result


def owned_run(argv, root, *, cwd, env, deadline, stop, drain_seconds=600, close_reserve=15):
    """One original subreaper owns every nested session; deadline never restarts.

    STOP is offered before signals. A hard deadline may truncate draining: that
    is UNKNOWN/failure, never a completed scientific or persistence receipt.
    """
    from research.mx_kaggle_20261025 import bounded
    root=Path(root);stop=Path(stop)
    if close_reserve<15 or not 0<=drain_seconds<=600:raise ValueError('Finite drain and original closeout reserve required')
    if stop.exists():raise RuntimeError('STOP before owned job')
    if deadline-time.monotonic()<=close_reserve:raise TimeoutError('No owned closeout window')
    root.mkdir(parents=True,exist_ok=False)
    # Original anchor independently closes orphans even if this controller dies.
    bounded.record(root/'COMMAND.json',dict(argv=list(map(str,argv)),cwd=str(Path(cwd).resolve()),
        anchor_deadline=deadline-5))
    owner=None;result=None;reason='command_exit';offset=0;pending=b''
    def relay():
        nonlocal offset,pending
        with (root/'CHILD.log').open('rb') as stream:
            stream.seek(offset);chunk=stream.read();offset=stream.tell()
        lines=(pending+chunk).split(b'\n');pending=lines.pop()
        for line in lines:
            try:value=json.loads(line)
            except (ValueError,UnicodeDecodeError):continue
            if isinstance(value,dict) and 'mx_setup_phase' in value:
                print(json.dumps(dict(mx_setup_phase=value['mx_setup_phase'])),flush=True)
            elif isinstance(value,dict) and len(value)==1 and next(iter(value)) in (
                'mx_boot','mx_boundary_request_id','mx_setup_phase','mx_launch_status'):
                print(json.dumps(value),flush=True)
    def interrupted(signum,frame):raise InterruptedError('Owned job interrupted')
    handlers={s:signal.getsignal(s) for s in (signal.SIGTERM,signal.SIGINT)}
    for s in handlers:signal.signal(s,interrupted)
    try:
        with (root/'CHILD.log').open('xb') as log:
            child=subprocess.Popen([sys.executable,'-B',str(Path(bounded.__file__).resolve()),'--anchor',str(root)],
                cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                owner=bounded.identity(child.pid)
                if owner is None:raise RuntimeError('Owned anchor identity unavailable')
                bounded.record(root/'OWNER.json',owner)
                while True:
                    relay()
                    # The original supervisor owns STOP draining AND publication.
                    # Observing its own normal STOP must not truncate either.
                    if time.monotonic()>=deadline-close_reserve:reason='deadline';break
                    if (root/'EXECUTED.json').exists():result=read(root/'EXECUTED.json');break
                    if child.poll() is not None:raise RuntimeError('Owned anchor lost')
                    time.sleep(.05)
            except BaseException:
                reason='exception';raise
            finally:
                # Do not let a second alarm/TERM interrupt exact-tree closeout.
                cleanup_handlers={s:signal.getsignal(s) for s in (*handlers,signal.SIGALRM)}
                for s in cleanup_handlers:signal.signal(s,signal.SIG_IGN)
                try:
                    if owner is not None:
                        others=lambda:any(p!=child.pid for p in bounded.members(child.pid))
                        orphaned=others()
                        if orphaned and stop.parent.is_dir():
                            stop.touch(exist_ok=True)
                            until=min(time.monotonic()+drain_seconds,deadline-close_reserve)
                            while others() and time.monotonic()<until:
                                relay();time.sleep(.05)
                        forced=bounded.close_group(child,owner,root,1)
                        relay()
                        bounded.record(root/'GROUP_CLOSED.json',dict(owner=owner,reason=reason,
                            forced=forced,orphaned_at_command_exit=orphaned,
                            stop_observed=stop.exists(),
                            live_group_members=bounded.members(child.pid),deadline_monotonic=deadline))
                finally:
                    for s,h in cleanup_handlers.items():signal.signal(s,h)
    finally:
        for s,h in handlers.items():signal.signal(s,h)
    if reason!='command_exit' or result is None or result['returncode']!=0 or orphaned:
        raise RuntimeError('Owned job incomplete or stopped; UNKNOWN, no replay')
    return result


def bootstrap(cfg):
    """Original indexed Python deb approach; no model/native qualification."""
    if cfg['total_seconds']!=4800:raise ValueError('Exact finite launch004 cap required')
    start=time.monotonic();epoch_end=min(time.time()+4800,cfg['not_after_epoch'])
    end=start+epoch_end-time.time()
    if epoch_end-time.time()<4680:raise TimeoutError('Frozen deployment window consumed before entry')
    if cfg['bootstrap_expires_at_epoch']<time.time()+300+1800+420:
        raise TimeoutError('Bootstrap cannot survive bounded setup; no installation')
    if sys.platform!='linux':raise ValueError('Kaggle Linux required')
    os.umask(0o077);home=Path(cfg['home']);home.resolve().relative_to(Path('/tmp'))
    home.mkdir(mode=0o700,exist_ok=False)
    bootstrap_end=start+300
    commands=0
    def command(argv,env=None):
        nonlocal commands
        commands+=1
        result=bounded.run(list(map(str,argv)),home/'bootstrap_commands'/str(commands),cwd=home,
            env=env or dict(os.environ),seconds=max(.001,bootstrap_end-time.monotonic()),
            grace=10,stop=home/'BOOTSTRAP_STOP')
        log.write((json.dumps(dict(command=commands,status=result['status']))+'\n').encode());log.flush()
        if result['status']!='PREPARATION_EXITED' or result['returncode']!=0 or result['group_closed'] is not True:
            raise RuntimeError('Original bounded bootstrap command did not close cleanly')
        if time.monotonic()>=bootstrap_end:raise TimeoutError('Interpreter bootstrap cap exhausted')
    with (home/'bootstrap.log').open('xb') as log:
        stage_source(cfg['packet_archive'],home/'source')
        sys.path.insert(0,str(home/'source'))
        from research.mx_kaggle_20261025 import bounded
        for path,digest in ((cfg['continuation_entry'],CONTINUATION),(cfg['revision_entry'],REVISION)):
            if sha(path)!=digest:raise ValueError('Continuation source differs')
        restored=home/'runtime';restored.mkdir()
        for name,row in cfg['python_files'].items():
            path=inside(cfg['python_mount'],name)
            if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise ValueError('Indexed Python bytes differ')
            if name.endswith('.deb'):command(['dpkg-deb','--extract',path,restored])
        exact=restored/'usr/bin/python3.13'
        env=dict(os.environ,LD_LIBRARY_PATH=str(restored/'usr/lib/x86_64-linux-gnu')+':'+os.environ.get('LD_LIBRARY_PATH',''),
            PYTHONHOME=str(restored/'usr'),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
        command([exact,'-m','venv','--without-pip',home/'bootstrap_venv'],env)
        env.pop('PYTHONHOME');python=home/'bootstrap_venv/bin/python'
        command([python,'-m','ensurepip'],env)
        import ctypes.util
        if ctypes.util.find_library('OSMesa') is None:
            command(['apt-get','update','-qq']);command(['apt-get','install','-y','--no-install-recommends','libosmesa6'])
        if ctypes.util.find_library('OSMesa') is None:raise ValueError('OSMesa unavailable')
    cfg=dict(cfg,provider_deadline_epoch=epoch_end);config=home/'LAUNCH_CONFIG.json';write(config,cfg)
    env['PYTHONPATH']=str(home/'source')
    owned_run([str(python),'-B',str(Path(__file__).resolve()),'--run',str(config)],home/'owned_job',
              cwd=home,env=env,deadline=end,stop=Path(cfg['settings_template']['run_root'])/'STOP')
    return read(home/'AFTER_SETUP_RESULT.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run');p.add_argument('--after-setup');a=p.parse_args()
    result=after_setup(a.after_setup) if a.after_setup else run(a.run)
    print(json.dumps(dict(mx_launch_status=result['status'])),flush=True)
