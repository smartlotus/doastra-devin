"""CPU-only two-round mailbox worker and shared bounded host primitives."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import stat
import sys
import time

from research.act_time_20261021.formal_access import (
    BoundaryPause, credential, remote, verify_envelope, request_id, validate_identity,
)
from research.act_time_20261021.formal_contract import digest, file_sha, read
from research.act_time_20261021.formal_ledger import durable_new
from research.act_time_kaggle_20261026.revision003.boundary_mailbox import (
    DriveContents, MailboxWorker, ExistingWindowsProducer, serve_request, require_bound_store,
)

PARENT = '1XDCGsy9P7yiXsJpkWCkG40AdZX9qRlKO'
TRANSPORT_SHA = '442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1'
PRIVATE_INPUT = '/kaggle/input/datasets/lotus30/acttime-boundary-private004/access.json'
REF = 'lotus30/acttime-boundary-cpu005'
ROUNDS = ('CPU_PRIVATE_EXCHANGE_ROUND_1', 'CPU_PRIVATE_EXCHANGE_ROUND_2')
RESULT = Path('/kaggle/working/ACTTIME_BOUNDARY_CPU005.json')
ZERO = dict(model_calls=0, native_calls=0, gpu_calls=0, qualification_calls=0, formal_episodes=0)


def load_transport(path):
    if file_sha(path) != TRANSPORT_SHA:
        raise ValueError('Original transport hash differs')
    spec = importlib.util.spec_from_file_location('acttime_probe_original_transport', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def verify_namespace_owner(api, namespace):
    if (namespace.get('parent_id') != PARENT or namespace.get('line') != 'act_time'
            or namespace.get('schema') != 'doastra.drive.namespace.v1'):
        raise ValueError('Original namespace only; replacement prohibited')
    response = api.request('GET', 'https://www.googleapis.com/drive/v3/files/' + PARENT,
                           params={'fields': 'id,mimeType,ownedByMe,appProperties'})
    try:
        meta = response.json()
    finally:
        response.close()
    if (meta.get('id') != PARENT or meta.get('ownedByMe') is not True
            or meta.get('mimeType') != 'application/vnd.google-apps.folder'
            or meta.get('appProperties', {}).get('doastra_line') != 'act_time'):
        raise ValueError('Existing ACT namespace owner/line not verified')
    return dict(parent_id=PARENT, owned_by_authenticated_account=True)


def validate_config(config):
    validate_identity(config['identity'])
    if (config.get('schema') != 'acttime.cpu-boundary-probe005.v1'
            or config.get('wall_seconds') != 600 or config.get('rounds') != list(ROUNDS)
            or config.get('required_seconds') != 240 or config.get('wait_seconds') != 180
            or config.get('private_input') != PRIVATE_INPUT or config.get('retry') is not False
            or config.get('kernel_ref') != REF or config.get('scientific_calls') != ZERO
            or config['identity']['endpoint'] != REF + '/version/1'
            or config['identity']['notebook_uuid'] != config['launch_nonce']):
        raise ValueError('Frozen CPU-only probe scope differs')


class SlowMailboxWorker(MailboxWorker):
    """Same protocol with bounded2/4/8-second mailbox read backoff."""
    def wait(self, path, rid):
        request_id(rid); name = Path(path).name
        if name == 'OFFER_'+rid+'.json':
            source = self.base / ('REQUEST_'+rid+'.json')
        elif name == 'CONFIRM_'+rid+'.json':
            source = self.base / ('ACTIVE_'+rid+'.json')
        else:
            raise ValueError('Unexpected handshake wait')
        self.mailbox.upload(source, self._remote(source.name))
        if name.startswith('OFFER_'): self.request_notice(rid)
        end = time.monotonic()+self.wait_seconds; pause=2
        while time.monotonic()<end:
            if (self.base/'STOP').exists(): raise BoundaryPause('STOP before handshake completion')
            try:
                self.mailbox.download(self._remote(name), path)
            except FileNotFoundError:
                time.sleep(min(pause, max(0, end-time.monotonic())))
                pause=min(8,pause*2);continue
            value=read(path);verify_envelope(value,self.identity,rid);return value
        raise TimeoutError('Bounded mailbox wait expired')


def private_permissions(folder):
    for path in [Path(folder)] + list(Path(folder).rglob('*')):
        if path.is_symlink(): raise ValueError('Private symlink forbidden')
        os.chmod(path, 0o700 if path.is_dir() else 0o600)
        if stat.S_IMODE(path.stat().st_mode) != (0o700 if path.is_dir() else 0o600):
            raise ValueError('Private file permissions differ')


def worker(config_path, source_root):
    """No secret/exception bodies are emitted. Only sanitized result in working."""
    config=read(config_path);validate_config(config)
    if sys.platform!='linux': raise ValueError('Kaggle Linux worker required')
    start=time.monotonic()
    result=dict(schema='acttime.cpu-boundary-result005.v1',status='NOT_COMPLETED',
                launch_nonce=config['launch_nonce'],config_sha256=file_sha(config_path),
                kernel_ref=REF,rounds=[],**ZERO)
    def expired(signum,frame): raise TimeoutError('CPU probe600s exhausted')
    remaining=signal.getitimer(signal.ITIMER_REAL)[0]
    signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,min(600,remaining) if remaining else 600)
    os.umask(0o077)
    private=Path('/tmp')/('acttime-private005-'+config['launch_nonce'])
    try:
        private.mkdir(mode=0o700,exist_ok=False)
        initial=private/'access-initial.json'
        # Only this exact private input; no globbing or printing its contents.
        original=Path(PRIVATE_INPUT)
        credential(original,file_sha(original),time.time()+420)
        with initial.open('xb') as stream: stream.write(original.read_bytes())
        os.chmod(initial,0o600)
        boot_sha=hashlib.sha256(Path('/proc/sys/kernel/random/boot_id').read_bytes()).hexdigest()
        result['os_boot_sha256']=boot_sha
        tr=load_transport(Path(source_root)/'drive_transport.py')
        auth=tr.ShortAuth(initial);api=tr.DriveAPI(auth)
        namespace=read(Path(source_root)/'NAMESPACE.json')
        result['namespace_owner']=verify_namespace_owner(api,namespace)
        store=tr.Store(api,private=private/'store')
        store.bind_namespace(namespace,'act_time')
        base=private/'worker';base.mkdir(mode=0o700)
        mailbox=DriveContents(store,config['logical_base'],config['launch_nonce'],PARENT)
        def probe(rid):
            require_bound_store(store,PARENT)
            path=private/'probes'/(rid+'.json')
            durable_new(path,dict(config['identity'],request_id=rid))
            return store.put(path,'act_time','cpu005-probe-'+config['launch_nonce']+'-'+rid,
                             file_sha(path),path.stat().st_size)
        actor=SlowMailboxWorker(base,config['identity'],auth,probe,mailbox=mailbox,
                                required_seconds=240,wait_seconds=180)
        for unit in ROUNDS:
            active=actor.boundary(unit)
            if hashlib.sha256(Path('/proc/sys/kernel/random/boot_id').read_bytes()).hexdigest()!=boot_sha:
                raise ValueError('OS boot changed within probe')
            result['rounds'].append(dict(request_id=active['request_id'],
                slot_sha256=active['sha256'],expires_at_epoch=active['expires_at_epoch'],
                provider_probe=active['provider_probe']))
            private_permissions(private)
        result['status']='CPU_TWO_ROUND_HANDSHAKE_PASS_HOST_CONFIRMATION_REQUIRED'
    except BaseException as exc:
        result['status']='FAILED_CLOSED_NO_RETRY'
        result['error_type']=type(exc).__name__
    finally:
        signal.alarm(0)
        result['elapsed_seconds']=time.monotonic()-start
        if private.exists():
            try: private_permissions(private);result['private_permissions_verified']=True
            except Exception: result['private_permissions_verified']=False;result['status']='FAILED_CLOSED_NO_RETRY'
        # No private payload, access token or raw exception text enters working.
        with RESULT.open('x',encoding='utf8') as stream: json.dump(result,stream,indent=2)
    print(json.dumps(dict(status=result['status'],rounds=len(result['rounds']),**ZERO)))
    return 0 if result['status'].startswith('CPU_TWO_ROUND_HANDSHAKE_PASS') else 1


def host_service(config, mailbox, private, guard_access, producer, protect_fn, *, max_seconds=600):
    """Exact two known request IDs; no dependency on unavailable session ID."""
    validate_config(config)
    if not 1<=max_seconds<=600: raise ValueError('Host finite600s cap required')
    end=time.monotonic()+max_seconds; rows=[]
    for index,unit in enumerate(ROUNDS,1):
        rid=f'{index:03d}-'+digest(unit)[:16];pause=3
        while time.monotonic()<end:
            try:
                done=serve_request(rid,mailbox=mailbox,identity=config['identity'],private=private,
                    guard_access=guard_access,producer=producer,protect_fn=protect_fn)
            except FileNotFoundError: done=False
            if done:
                rows.append(dict(request_id=rid,status='HOST_COMPLETE'));break
            time.sleep(min(pause,max(0,end-time.monotonic())));pause=min(15,pause*2)
        else: raise TimeoutError('Host600s deadline; no retry')
    return dict(status='HOST_TWO_ROUND_COMPLETE',launch_nonce=config['launch_nonce'],rounds=rows,**ZERO)


def accept(worker_result,host_result,config):
    validate_config(config)
    allowed={'schema','status','launch_nonce','config_sha256','kernel_ref','rounds',
             'os_boot_sha256','namespace_owner','elapsed_seconds','private_permissions_verified',*ZERO}
    if set(worker_result)-allowed:
        raise ValueError('Unexpected output fields; sanitized whitelist required')
    if any(set(row)!={'request_id','slot_sha256','expires_at_epoch','provider_probe'} for row in worker_result.get('rounds',[])):
        raise ValueError('Unexpected round output fields')
    expected=[f'{i:03d}-'+digest(u)[:16] for i,u in enumerate(ROUNDS,1)]
    if (worker_result.get('schema')!='acttime.cpu-boundary-result005.v1'
            or worker_result.get('kernel_ref')!=REF
            or worker_result.get('status')!='CPU_TWO_ROUND_HANDSHAKE_PASS_HOST_CONFIRMATION_REQUIRED'
            or host_result.get('status')!='HOST_TWO_ROUND_COMPLETE'
            or worker_result.get('launch_nonce')!=config['launch_nonce']
            or host_result.get('launch_nonce')!=config['launch_nonce']
            or [r['request_id'] for r in worker_result.get('rounds',[])]!=expected
            or [r['request_id'] for r in host_result.get('rounds',[])]!=expected
            or worker_result.get('private_permissions_verified') is not True
            or worker_result.get('namespace_owner')!={'parent_id':PARENT,'owned_by_authenticated_account':True}
            or not 0<worker_result.get('elapsed_seconds',9999)<=600
            or len(worker_result.get('os_boot_sha256',''))!=64
            or any(v.get(k)!=0 for v in (worker_result,host_result) for k in ZERO)):
        raise ValueError('Actual two-sided CPU acceptance evidence incomplete')
    for row in worker_result['rounds']:
        receipt=row['provider_probe']
        if (set(receipt)-{'file_id','parent_id','line','generation','bytes','sha256','tier','committed_at_utc'}
                or receipt.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
                or receipt.get('parent_id')!=PARENT or not receipt.get('file_id')):
            raise ValueError('Real provider probe receipt missing')
    return dict(status='CPU_PRIVATE_BOUNDARY_TWO_ROUND_ACCEPTED_NOT_SCIENTIFIC_ADMISSION',
                launch_nonce=config['launch_nonce'],**ZERO)
