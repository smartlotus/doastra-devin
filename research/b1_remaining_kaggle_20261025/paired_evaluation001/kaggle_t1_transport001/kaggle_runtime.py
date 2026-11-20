"""Bounded Kaggle kernel adapter for the frozen original B1 T1 handshake.

The adapter only wires three existing pieces together: the accepted input
packet, the event-scoped ``Contents`` mirror and the frozen protocol modules
loaded from ``reports/branch1_t1_confirm_r2_qual_20261021`` by path.  It does
not create credentials, allocate providers, unpack the packet or run science.
The notebook it builds is a single finite attempt: an uncertain outcome is
terminal and is never re-submitted.

``verify_input`` must pass before ``worker_main`` is reached, so a packet whose
bytes or SHA differ from the accepted receipt is rejected before any event
handshake starts.
"""
import hashlib
import importlib
import json
import math
import os
import re
import sys
import time
import uuid
from pathlib import Path, PurePosixPath

from . import relay
from . import store_backend

ROOT = Path(__file__).resolve().parents[4]
ACCEPTED_RECEIPT = (ROOT / 'reports/b1_remaining_kaggle_20261025/paired_evaluation001/'
                    'input_publication002/verified_ranges/001/RESULT.json')

RECEIPT_CAP = 16384
NOTEBOOK_CAP = 65536
INPUT_CHUNK = 1 << 20
HARD_RESERVE = 300


def _accepted(receipt):
    """Validate and normalise the canonical accepted input publication receipt."""
    if isinstance(receipt, (str, os.PathLike)):
        path = Path(receipt)
        raw = path.read_bytes()
        if not 0 < len(raw) <= NOTEBOOK_CAP:
            raise ValueError('Bounded accepted receipt required')
        receipt = json.loads(raw)
    if not isinstance(receipt, dict):
        raise ValueError('Accepted input receipt mapping required')
    provider = receipt.get('provider_receipt')
    total, verified = receipt.get('total_bytes'), receipt.get('verified_bytes')
    if (receipt.get('status') != 'SOURCE_ASSET_PROVIDER_FULL_SHA_COMMITTED'
            or not isinstance(total, int) or total != verified
            or not isinstance(provider, dict)
            or provider.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or provider.get('bytes') != total
            or not re.fullmatch('[0-9a-f]{64}', str(provider.get('sha256', '')))
            or receipt.get('errors') not in ([], None)):
        raise ValueError('Accepted input publication receipt required')
    return dict(bytes=total, sha256=provider['sha256'], status=receipt['status'],
                tier=provider['tier'], file_id=provider.get('file_id'),
                generation=provider.get('generation'),
                committed_at_utc=provider.get('committed_at_utc'), value=receipt)


def verify_input(packet, receipt, *, chunk_size=INPUT_CHUNK):
    """Stream the packet and require the accepted byte count and SHA-256.

    A size mismatch is refused before hashing; a digest mismatch is raised
    before any caller can start a handshake.
    """
    expected = _accepted(receipt)
    path = Path(packet)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    if type(chunk_size) is not int or not 0 < chunk_size <= 64 * INPUT_CHUNK:
        raise ValueError('Bounded stream chunk required')
    if path.stat().st_size != expected['bytes']:
        raise ValueError('Input packet byte count differs from the accepted receipt')
    digest = hashlib.sha256()
    total = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(chunk_size), b''):
            total += len(block)
            digest.update(block)
            if total > expected['bytes']:
                raise ValueError('Input packet byte count differs from the accepted receipt')
    if total != expected['bytes'] or digest.hexdigest() != expected['sha256']:
        raise ValueError('Input packet SHA-256 differs from the accepted receipt')
    return dict(status='INPUT_PACKET_VERIFIED', packet=str(path), bytes=total,
                sha256=digest.hexdigest(), receipt_status=expected['status'],
                receipt_tier=expected['tier'], provider_file_id=expected['file_id'],
                generation=expected['generation'],
                committed_at_utc=expected['committed_at_utc'])


def finite_deadline(deadline, hard=None, *, reserve=HARD_RESERVE):
    """One finite future relay deadline that preserves the hard-deadline reserve."""
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= time.time():
        raise ValueError('Finite future relay deadline required')
    if hard is not None:
        if type(hard) not in (int, float) or not math.isfinite(hard):
            raise ValueError('Finite hard deadline required')
        if deadline > hard - reserve:
            raise ValueError('Relay deadline must preserve the hard-deadline reserve')
    return float(deadline)


def worker_main(base, state, objects, binding, campaign, contents, protocol_dir,
                request_id, deadline, modules=None):
    """One worker boundary attempt with injected Contents; never replayed here."""
    deadline = finite_deadline(deadline, binding.get('hard_deadline_epoch'))
    return relay.worker_exchange(base, state, objects, binding, campaign, contents,
                                 protocol_dir, request_id, deadline, modules=modules)


def host_main(contents, host_root, binding, auth, protocol_dir, private, request_id,
              deadline, modules=None):
    """One existing-owner host handshake; the caller supplies existing auth."""
    deadline = finite_deadline(deadline, binding.get('hard_deadline_epoch'))
    return relay.host_exchange(contents, host_root, binding, auth, protocol_dir,
                               private, request_id, deadline, modules=modules)


def copy_logs(private, destination, names=('boot.log', 'worker.log')):
    """Copy private logs byte-for-byte; called even when the child fails."""
    private, destination = Path(private), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in names:
        if not isinstance(name, str) or '/' in name or '\\' in name or name in ('', '.', '..'):
            raise ValueError('Plain log name required')
        source = private / name
        if not source.is_file():
            rows.append(dict(name=name, status='ABSENT'))
            continue
        raw = source.read_bytes()
        target = destination / name
        if target.exists():
            if target.read_bytes() != raw:
                raise ValueError('Copied log bytes differ from the private log')
        else:
            temporary = target.with_name('.' + name + '.pending')
            with temporary.open('xb') as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, target)
            temporary.unlink()
        rows.append(dict(name=name, status='COPIED', bytes=len(raw),
                         sha256=hashlib.sha256(raw).hexdigest()))
    return rows


class ProbeObjects:
    """Boundary probe through the existing owner Store with full-byte readback."""

    pending = False

    def __init__(self, store):
        if not callable(getattr(store, 'put', None)):
            raise ValueError('Existing owner Store with put() required')
        self.store = store

    def put(self, path, generation, cap):
        path = Path(path)
        if type(cap) is not int or not 0 < cap <= 1 << 20:
            raise ValueError('Bounded probe cap required')
        raw = path.read_bytes()
        if not 0 < len(raw) <= cap:
            raise ValueError('Bounded probe bytes required')
        if not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', str(generation)):
            raise ValueError('Safe probe generation required')
        digest = hashlib.sha256(raw).hexdigest()
        source = path.with_name(path.name + '.probe.source')
        with source.open('xb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        proof = self.store.put(source, store_backend.LINE, generation, digest, len(raw))
        required = dict(parent_id=store_backend.PARENT, line=store_backend.LINE,
                        generation=generation, sha256=digest, bytes=len(raw),
                        tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK')
        if (not isinstance(proof, dict)
                or any(proof.get(key) != value for key, value in required.items())
                or not proof.get('file_id')):
            raise ValueError('Probe provider full-byte receipt differs')
        return dict(tier=proof['tier'], sha256=digest, bytes=len(raw))


def load_store(reference, root, config):
    """Load an existing owner store factory; this creates no credential."""
    if not isinstance(reference, str) or not re.fullmatch(
            r'[A-Za-z_][A-Za-z0-9_]*:[A-Za-z_][A-Za-z0-9_]*', reference):
        raise ValueError('Existing store factory module:attribute required')
    if not isinstance(config, dict):
        raise ValueError('Store factory configuration mapping required')
    root = str(Path(root))
    if root not in sys.path:
        sys.path.insert(0, root)
    module = importlib.import_module(reference.split(':', 1)[0])
    factory = getattr(module, reference.split(':', 1)[1], None)
    if not callable(factory):
        raise ValueError('Store factory attribute is not callable')
    store = factory(**config)
    if (not callable(getattr(store, 'put', None))
            or not isinstance(getattr(store, 'private', None), (str, os.PathLike))):
        raise ValueError('Existing owner Store with private directory required')
    return store


WORKER_ENTRY = '''"""One bounded Kaggle T1 worker child; the parent never re-submits it."""
import json
import os
import sys
import types
from pathlib import Path

CONFIG = json.loads(Path(sys.argv[1]).read_bytes())
ADAPTER = Path(CONFIG['adapter_dir'])
PACKAGE = types.ModuleType('b1_kaggle_adapters')
PACKAGE.__path__ = [str(ADAPTER)]
sys.modules['b1_kaggle_adapters'] = PACKAGE
from b1_kaggle_adapters import contents, kaggle_runtime, store_backend

BASE = Path(CONFIG['base'])
INTENT = BASE / 'private/child.intent.json'
if INTENT.exists():
    raise SystemExit('CHILD_INTENT_EXISTS_NO_REPLAY')
with INTENT.open('xb') as stream:
    stream.write((json.dumps(dict(pid=os.getpid(),
        deadline_epoch=CONFIG['deadline_epoch'], no_replay=True), sort_keys=True) + '\\n').encode())

STORE = kaggle_runtime.load_store(CONFIG['store_factory'], CONFIG['code_root'],
                                  CONFIG['store_config'])
BACKEND = store_backend.Backend(STORE)
EVENT = contents.Contents(BACKEND, CONFIG['private'], CONFIG['remote'],
                          CONFIG['context'], CONFIG['request_id'])
RESULT = kaggle_runtime.worker_main(BASE, CONFIG['state'], kaggle_runtime.ProbeObjects(STORE),
    CONFIG['binding'], CONFIG['campaign'], EVENT, CONFIG['protocol_dir'],
    CONFIG['request_id'], CONFIG['deadline_epoch'])
SUMMARY = dict(status='WORKER_EXCHANGE_COMPLETE', request_id=RESULT['request_id'],
               candidate_sha256=RESULT['candidate_sha256'], endpoint=RESULT['endpoint'],
               active_receipt_sha256=RESULT['active_receipt_sha256'])
with (BASE / 'private/WORKER_RESULT.json').open('xb') as stream:
    stream.write((json.dumps(SUMMARY, sort_keys=True) + '\\n').encode())
print(json.dumps(SUMMARY, sort_keys=True))
'''


def _posix(value, name):
    if not isinstance(value, str) or '\\' in value:
        raise ValueError('Absolute POSIX path required: ' + name)
    path = PurePosixPath(value)
    if not path.is_absolute() or '..' in path.parts:
        raise ValueError('Absolute POSIX path required: ' + name)
    return value


def _text(value, name):
    item = value.get(name)
    if not isinstance(item, str) or not item:
        raise ValueError('Text field required: ' + name)
    return item


def _number(value, name, default=None):
    item = value.get(name, default)
    if type(item) not in (int, float) or not math.isfinite(item):
        raise ValueError('Finite number required: ' + name)
    return float(item)


def _notebook_payload(value):
    if not isinstance(value, dict):
        raise ValueError('Notebook value mapping required')
    if value.get('receipt') is None:
        raise ValueError('Accepted input receipt required')
    accepted = _accepted(value['receipt'])
    mount = _posix(value.get('mount', '/kaggle/input'), 'mount')
    packet = _posix(value.get('packet'), 'packet')
    if not packet.startswith(mount.rstrip('/') + '/'):
        raise ValueError('Packet must live on the mounted Kaggle input dataset')
    code_root = _posix(value.get('code_root'), 'code_root')
    adapter_dir = _posix(value.get('adapter_dir', code_root + '/kaggle_t1_transport001'),
                         'adapter_dir')
    protocol_dir = _posix(value.get(
        'protocol_dir', code_root + '/reports/branch1_t1_confirm_r2_qual_20261021'),
        'protocol_dir')
    work = _posix(value.get('work', '/kaggle/working/b1_t1'), 'work')
    remote = _posix(value.get('remote'), 'remote')
    context = value.get('context')
    if (not isinstance(context, dict)
            or set(context) != {'task_id', 'endpoint', 'notebook_uuid', 'source_packet_sha256'}):
        raise ValueError('Exact Contents context fields required')
    if (context['task_id'] != 'B1-PAIRED-EVAL-20261027'
            or not isinstance(context['endpoint'], str) or not context['endpoint']):
        raise ValueError('B1 task and endpoint required')
    if not isinstance(context['notebook_uuid'], str):
        raise ValueError('Notebook UUID required')
    try:
        uuid.UUID(context['notebook_uuid'])
    except ValueError:
        raise ValueError('Notebook UUID required') from None
    if context['source_packet_sha256'] != accepted['sha256']:
        raise ValueError('Context source SHA differs from the accepted receipt')
    request_id = value.get('request_id')
    if not isinstance(request_id, str) or not re.fullmatch(
            'data_renew_[0-9]{3}|qualification_renewal', request_id):
        raise ValueError('Original event request ID required')
    slot = value.get('slot')
    if not isinstance(slot, dict) or set(slot) != {'path', 'sha256'}:
        raise ValueError('Existing worker slot path/SHA required')
    slot_path = _posix(slot['path'], 'slot.path')
    if not slot_path.startswith(mount.rstrip('/') + '/'):
        raise ValueError('Existing worker slot must be on the mounted private dataset')
    if not re.fullmatch('[0-9a-f]{64}', str(slot['sha256'])):
        raise ValueError('Existing worker slot SHA required')
    store_factory = _text(value, 'store_factory')
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*:[A-Za-z_][A-Za-z0-9_]*', store_factory):
        raise ValueError('Existing store factory module:attribute required')
    store_config = value.get('store_config', {})
    if not isinstance(store_config, dict):
        raise ValueError('Store factory configuration mapping required')
    binding = value.get('binding')
    if not isinstance(binding, dict):
        raise ValueError('Binding mapping required')
    if binding.get('endpoint') != context['endpoint']:
        raise ValueError('Binding endpoint differs from the Contents context')
    execution_mode = binding.get('execution_mode', 'KAGGLE_KERNEL_T1')
    if (not isinstance(execution_mode, str) or not execution_mode
            or execution_mode == 'LOCAL_PROTOCOL_FIXTURE'):
        raise ValueError('A Kaggle run cannot claim the local fixture mode')
    relay_seconds = _number(value, 'relay_seconds')
    hard_seconds = _number(value, 'hard_seconds')
    wait_seconds = _number(value, 'wait_seconds', 10)
    max_child_seconds = _number(value, 'max_child_seconds', hard_seconds)
    if not 0 < relay_seconds <= 14400:
        raise ValueError('Finite relay seconds required')
    if hard_seconds < relay_seconds + HARD_RESERVE:
        raise ValueError('Hard deadline must keep the 300s reserve')
    if not 0 < wait_seconds <= 180 or relay_seconds < wait_seconds + 5:
        raise ValueError('Credential wait must fit inside the relay deadline')
    if not relay_seconds <= max_child_seconds <= 86400:
        raise ValueError('Child window must cover the relay deadline')
    payload = dict(mount=mount, packet=packet, code_root=code_root, adapter_dir=adapter_dir,
                   protocol_dir=protocol_dir, work=work, remote=remote,
                   context=dict(context), request_id=request_id,
                   slot=dict(path=slot_path, sha256=slot['sha256']),
                   store_factory=store_factory, store_config=store_config,
                   binding=dict(endpoint=binding['endpoint'], execution_mode=execution_mode),
                   timing=dict(relay_seconds=relay_seconds, hard_seconds=hard_seconds,
                               wait_seconds=wait_seconds,
                               max_child_seconds=max_child_seconds),
                   receipt=accepted['value'])
    try:
        raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    except (TypeError, ValueError):
        raise ValueError('JSON notebook configuration required') from None
    if not 0 < len(raw) <= NOTEBOOK_CAP:
        raise ValueError('Bounded notebook configuration required')
    return payload


_BOOT = r'''"""B1 T1 Kaggle transport boot: verify the accepted packet, then publish one READY receipt."""
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

PAYLOAD = __PAYLOAD__
STARTED = time.time()
WORK = Path(PAYLOAD['work'])
RECEIPTS = WORK / 'receipts'
LOGS = WORK / 'logs'
PRIVATE = WORK / 'private'
for FOLDER in (RECEIPTS, LOGS, PRIVATE):
    FOLDER.mkdir(parents=True, exist_ok=True)
BOOT = PRIVATE / 'boot.log'


def note(event, **fields):
    row = json.dumps(dict(event=event, epoch=time.time(), **fields), sort_keys=True) + '\n'
    with BOOT.open('ab') as stream:
        if stream.tell() < 65536:
            stream.write(row.encode('utf-8')[:4096])
    print(row, end='')


def receipt(name, value):
    raw = (json.dumps(value, sort_keys=True, allow_nan=False) + '\n').encode()
    if not 0 < len(raw) <= 16384:
        raise ValueError('Bounded receipt required: ' + name)
    path = RECEIPTS / name
    if path.exists():
        raise RuntimeError('Receipt already exists; no replay: ' + name)
    temporary = path.with_name('.' + name + '.' + str(os.getpid()) + '.pending')
    with temporary.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()
    return dict(name=name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


note('boot_start', packet=PAYLOAD['packet'], work=str(WORK))
try:
    if (RECEIPTS / 'READY.json').exists():
        raise RuntimeError('READY receipt already exists; this kernel already attempted the exchange')
    if not PAYLOAD['packet'].startswith(PAYLOAD['mount'].rstrip('/') + '/'):
        raise ValueError('Packet is not on the mounted Kaggle input dataset')
    PACKAGE = types.ModuleType('b1_kaggle_adapters')
    PACKAGE.__path__ = [PAYLOAD['adapter_dir']]
    sys.modules['b1_kaggle_adapters'] = PACKAGE
    from b1_kaggle_adapters import kaggle_runtime
    ADAPTER = Path(PAYLOAD['adapter_dir'])
    PROTOCOL = Path(PAYLOAD['protocol_dir'])
    SOURCES = {}
    for SOURCE in (ADAPTER / 'contents.py', ADAPTER / 'relay.py',
                   ADAPTER / 'store_backend.py', ADAPTER / 'kaggle_runtime.py',
                   PROTOCOL / 'protocol.py', PROTOCOL / 'boundary.py',
                   PROTOCOL / 'controller_offer.py'):
        SOURCES[SOURCE.name] = dict(path=str(SOURCE), bytes=SOURCE.stat().st_size,
                                    sha256=sha(SOURCE))
    SLOT = Path(PAYLOAD['slot']['path'])
    if sha(SLOT) != PAYLOAD['slot']['sha256']:
        raise ValueError('Existing worker access slot bytes differ from the bound SHA')
    SLOT_TARGET = PRIVATE / 'access.json'
    if SLOT_TARGET.exists():
        raise RuntimeError('Worker private slot already exists; no replay')
    with SLOT_TARGET.open('xb') as stream:
        stream.write(SLOT.read_bytes())
        stream.flush()
        os.fsync(stream.fileno())
    if sha(SLOT_TARGET) != PAYLOAD['slot']['sha256']:
        raise ValueError('Copied worker access slot bytes differ')
    INPUT = kaggle_runtime.verify_input(PAYLOAD['packet'], PAYLOAD['receipt'])
    READY_EPOCH = time.time()
    READY = dict(schema='doastra.b1.kaggle_t1.ready.v1',
                 status='INPUT_VERIFIED_READY_FOR_WORKER', input=INPUT,
                 slot_sha256=PAYLOAD['slot']['sha256'], sources=SOURCES,
                 code_root=PAYLOAD['code_root'], protocol_dir=PAYLOAD['protocol_dir'],
                 remote=PAYLOAD['remote'], request_id=PAYLOAD['request_id'],
                 context=PAYLOAD['context'], endpoint=PAYLOAD['binding']['endpoint'],
                 started_epoch=STARTED, ready_epoch=READY_EPOCH,
                 deadline_epoch=READY_EPOCH + PAYLOAD['timing']['relay_seconds'],
                 hard_deadline_epoch=READY_EPOCH + PAYLOAD['timing']['hard_seconds'],
                 provider_file_id=INPUT['provider_file_id'],
                 no_replay=True, resubmitted=False)
    note('input_verified', bytes=INPUT['bytes'], sha256=INPUT['sha256'])
    receipt('READY.json', READY)
except BaseException as error:
    note('boot_rejected', error_type=type(error).__name__, error=str(error)[:300])
    if not (RECEIPTS / 'READY.json').exists():
        receipt('READY.json', dict(schema='doastra.b1.kaggle_t1.ready.v1',
            status='PREFLIGHT_REJECTED', error_type=type(error).__name__,
            error=str(error)[:300], packet=PAYLOAD['packet'],
            started_epoch=STARTED, ready_epoch=time.time(), no_replay=True))
    raise
'''

_WORKER = r'''"""B1 T1 Kaggle transport worker: one bounded child attempt; logs survive failure."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

if 'receipt' not in globals() or 'PAYLOAD' not in globals():
    raise RuntimeError('Run the boot cell first')
if 'kaggle_runtime' not in globals():
    raise RuntimeError('Boot did not import the adapter; no worker started')
READY_PATH = RECEIPTS / 'READY.json'
if (RECEIPTS / 'RESULT.json').exists():
    raise RuntimeError('RESULT receipt already exists; no replay')
if not READY_PATH.is_file():
    raise RuntimeError('READY receipt absent; boot did not complete')
READY = json.loads(READY_PATH.read_bytes())
if READY.get('status') != 'INPUT_VERIFIED_READY_FOR_WORKER':
    receipt('RESULT.json', dict(schema='doastra.b1.kaggle_t1.result.v1',
        status='WORKER_REFUSED_PREFLIGHT_NOT_READY', ready_status=READY.get('status'),
        finished_epoch=time.time(), no_replay=True, resubmitted=False))
    raise RuntimeError('Boot preflight rejected; no worker was started')
CONFIG = dict(base=str(WORK), private=str(PRIVATE), remote=PAYLOAD['remote'],
    context=PAYLOAD['context'], request_id=PAYLOAD['request_id'],
    state=dict(opened_root=None, scientific_write_inflight=False, credential_renewals=0),
    binding=dict(boundary_protocol='doastra.b1.T1.kernel_free.v1',
        endpoint=READY['endpoint'], hard_deadline_epoch=READY['hard_deadline_epoch'],
        execution_mode=PAYLOAD['binding']['execution_mode']),
    campaign=dict(credential_required_validity_seconds=1290,
        credential_wait_seconds=PAYLOAD['timing']['wait_seconds']),
    deadline_epoch=READY['deadline_epoch'], adapter_dir=PAYLOAD['adapter_dir'],
    code_root=PAYLOAD['code_root'], protocol_dir=PAYLOAD['protocol_dir'],
    store_factory=PAYLOAD['store_factory'], store_config=PAYLOAD['store_config'])
CONFIG_PATH = WORK / 'WORKER_CONFIG.json'
with CONFIG_PATH.open('xb') as stream:
    stream.write((json.dumps(CONFIG, sort_keys=True, allow_nan=False) + '\n').encode())
    stream.flush()
    os.fsync(stream.fileno())
ENTRY = WORK / 'worker_entry.py'
with ENTRY.open('xb') as stream:
    stream.write(kaggle_runtime.WORKER_ENTRY.encode('utf-8'))
LOG = PRIVATE / 'worker.log'
CHILD_WINDOW = max(1.0, min(PAYLOAD['timing']['max_child_seconds'],
                            READY['deadline_epoch'] + 60 - time.time()))
STARTED_WORKER = time.time()
EXIT_CODE, TIMED_OUT, INTERRUPTED = None, False, False
try:
    with LOG.open('xb') as stream:
        try:
            PROCESS = subprocess.run([sys.executable, '-B', str(ENTRY), str(CONFIG_PATH)],
                cwd=str(WORK), stdout=stream, stderr=subprocess.STDOUT,
                check=False, timeout=CHILD_WINDOW)
        except subprocess.TimeoutExpired:
            TIMED_OUT = True
        else:
            EXIT_CODE = PROCESS.returncode
except BaseException:
    INTERRUPTED = True
    raise
finally:
    COPIED = kaggle_runtime.copy_logs(PRIVATE, LOGS, names=('boot.log', 'worker.log'))
    CHILD = None
    CHILD_PATH = PRIVATE / 'WORKER_RESULT.json'
    if CHILD_PATH.is_file() and CHILD_PATH.stat().st_size <= 16384:
        CHILD = json.loads(CHILD_PATH.read_bytes())
    if not (RECEIPTS / 'RESULT.json').exists():
        if TIMED_OUT:
            STATUS = 'WORKER_EXCHANGE_TIMEOUT_TERMINAL'
        elif INTERRUPTED:
            STATUS = 'WORKER_EXCHANGE_INTERRUPTED_TERMINAL'
        elif (EXIT_CODE == 0 and isinstance(CHILD, dict)
              and CHILD.get('status') == 'WORKER_EXCHANGE_COMPLETE'):
            STATUS = 'WORKER_EXCHANGE_COMPLETE'
        elif EXIT_CODE == 0:
            STATUS = 'WORKER_EXCHANGE_UNCERTAIN_TERMINAL'
        else:
            STATUS = 'WORKER_EXCHANGE_FAILED_TERMINAL'
        receipt('RESULT.json', dict(schema='doastra.b1.kaggle_t1.result.v1',
            status=STATUS, request_id=PAYLOAD['request_id'], exit_code=EXIT_CODE,
            timed_out=TIMED_OUT, interrupted=INTERRUPTED, child_seconds=CHILD_WINDOW,
            started_epoch=STARTED_WORKER, finished_epoch=time.time(),
            ready_sha256=hashlib.sha256(READY_PATH.read_bytes()).hexdigest(),
            logs=COPIED, child=CHILD, no_replay=True, resubmitted=False))
'''

_MARKDOWN = '''# B1 T1 Kaggle transport (bounded, no replay)

Generated by `kaggle_runtime.build_notebook`. This kernel has not been bound
to a real Kaggle run yet.

- verifies the accepted B1 input packet (SHA-256 and byte count) before any
  handshake and refuses on mismatch;
- mirrors exactly one worker T1 exchange through the existing event `Contents`
  store under a finite relay deadline;
- writes bounded READY/RESULT receipts and copies the boot/worker private logs
  even when the child exits non-zero or the kernel interrupts it;
- a timeout, failure or uncertain PUT is terminal: the kernel never
  re-submits.

Prerequisites: the private input dataset mounted read-only, the adapter and
frozen protocol sources on a mounted code dataset, an existing owner store
factory, and an existing confirmed `private/access.json` slot. No credential
is created here.
'''


def build_notebook(value, destination):
    """Write a draft nbformat-4 Kaggle kernel; submission is not part of this."""
    payload = _notebook_payload(value)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
    boot = _BOOT.replace('__PAYLOAD__', repr(payload))
    worker = _WORKER
    cells = [
        dict(id='b1-t1-scope-' + digest, cell_type='markdown', metadata={},
             source=_MARKDOWN.splitlines(keepends=True)),
        dict(id='b1-t1-boot-' + digest, cell_type='code', metadata={},
             execution_count=None, outputs=[], source=boot.splitlines(keepends=True)),
        dict(id='b1-t1-worker-' + digest, cell_type='code', metadata={},
             execution_count=None, outputs=[], source=worker.splitlines(keepends=True)),
    ]
    for cell in cells:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), cell['id'], 'exec')
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata=dict(kernelspec=dict(name='python3', language='python',
                                                  display_name='Python 3'),
                                  language_info=dict(name='python')),
                    cells=cells)
    raw = (json.dumps(notebook, indent=1, sort_keys=True) + '\n').encode()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return dict(status='NOTEBOOK_DRAFT_WRITTEN_NOT_SUBMITTED', path=str(destination),
                bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                cells=len(cells), request_id=payload['request_id'],
                source_packet_sha256=payload['context']['source_packet_sha256'],
                no_replay=True, submitted=False)
