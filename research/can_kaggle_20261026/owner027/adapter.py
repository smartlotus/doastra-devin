"""Finite batch external owner. Drive mailbox; no allocation/cancel/replay API.

Provider operations use the existing DriveAPI and Kaggle authentication adapter.
Production requires an actual submission response and original dispatch clock.
No notebook identity is treated as an interactive session identity.
"""
import argparse
import ctypes
import hashlib
import importlib.util
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

API = 'https://www.googleapis.com/drive/v3/'
UPLOAD = 'https://www.googleapis.com/upload/drive/v3/files/'
LIMIT = 32768
TERMINAL = {'COMPLETE', 'ERROR', 'CANCELED', 'CANCELLED'}


def encode(value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    if len(raw) > LIMIT:
        raise ValueError('Small control messages only')
    return raw


def write(path, value):
    with Path(path).open('xb') as stream:
        stream.write(encode(value)); stream.flush(); os.fsync(stream.fileno())


def read(path):
    raw = Path(path).read_bytes()
    if len(raw) > LIMIT:
        raise ValueError('Bounded JSON required')
    return json.loads(raw)


def remaining(deadline):
    if not math.isfinite(deadline) or deadline-time.time() <= 1:
        raise TimeoutError('Original deadline exhausted')
    return min(30, deadline-time.time()-1)


def bounded(function, deadline):
    """Linux fork isolates existing blocking HTTP; reserve teardown inside bound."""
    seconds = remaining(deadline)
    ctx = multiprocessing.get_context('fork')
    recv, send = ctx.Pipe(duplex=False)
    parent_pid = os.getpid()
    def child():
        recv.close()
        # DriveAPI is HTTP-only and creates no grandchildren. If its owner dies,
        # this isolated call must also die rather than outlive the finite owner.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, 9, 0, 0, 0) != 0 or os.getppid() != parent_pid:
            os._exit(91)
        try:
            send.send((True, function()))
        except BaseException as exc:
            try:
                send.send((False, type(exc).__name__))
            except (BrokenPipeError, EOFError):
                pass
        finally:
            send.close()
    process = ctx.Process(target=child)
    process.start(); send.close()
    try:
        if not recv.poll(seconds):
            raise TimeoutError('Operation unknown; no write replay')
        ok, value = recv.recv()
        if not ok:
            raise RuntimeError('Bounded operation failed: '+value)
        return value
    finally:
        recv.close()
        process.join(timeout=max(0, min(.2, deadline-time.time())))
        if process.is_alive():
            process.kill()
            process.join(timeout=max(0, min(.5, deadline-time.time())))
        if process.is_alive():
            raise RuntimeError('Owned operation exit unconfirmed')


def bind(submission, clock, contract, digest):
    """Normalize real SaveKernel response. Caller preserves original raw inputs."""
    def field(camel, snake):
        return submission[camel] if camel in submission else submission[snake]
    invalid_keys = ('invalidSources', 'invalid_sources', 'invalidDatasetSources', 'invalid_dataset_sources',
        'invalidKernelSources', 'invalid_kernel_sources', 'invalidModelSources', 'invalid_model_sources',
        'invalidCompetitionSources', 'invalid_competition_sources', 'invalidTags', 'invalid_tags')
    if submission.get('error') or any(submission.get(k) for k in invalid_keys):
        raise ValueError('Successful real submission response required')
    ref = submission['ref'].removeprefix('/code/')
    version = field('versionNumber', 'version_number')
    notebook = field('kernelId', 'kernel_id')
    if not re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_-]+', ref):
        raise ValueError('Exact provider ref required')
    if type(version) is not int or version < 1 or type(notebook) is not int or notebook < 1:
        raise ValueError('Actual notebook/version response required')
    start, seconds = clock['submitted_at_epoch'], clock['total_seconds']
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in (start, seconds)):
        raise ValueError('Finite original clock required')
    if start > time.time() or seconds <= 0 or clock['native_seconds_cap'] != 605:
        raise ValueError('Original submission clock and unchanged 605-second scope required')
    hard = contract['hard_deadline_epoch']
    if (any(type(contract[k]) not in (int, float) or not math.isfinite(contract[k])
            for k in ('restore_deadline_epoch', 'release_trigger_epoch', 'hard_deadline_epoch'))
        or not isinstance(contract['endpoint'], str) or not contract['endpoint']):
        raise ValueError('Finite original contract and actual endpoint required')
    if not start < contract['restore_deadline_epoch'] < contract['release_trigger_epoch'] < hard <= start+seconds:
        raise ValueError('Contract exceeds original finite request duration')
    if not re.fullmatch('[a-f0-9]{64}', digest):
        raise ValueError('Contract digest required')
    identity = dict(endpoint=contract['endpoint'], contract_sha256=digest,
        release_trigger_epoch=contract['release_trigger_epoch'], hard_deadline_epoch=hard,
        submission_id=ref, submission_version=str(version), notebook_id=notebook,
        submitted_at_epoch=start, total_seconds=seconds, native_seconds_cap=605,
        task_url=f'https://www.kaggle.com/code/{ref}/versions/{version}')
    # Contract digest is known before submit; actual response is delivered after
    # submit through fresh DISCOVER/ACK, never by an assumed shared local file.
    identity['channel'] = digest
    identity['original_submission'] = submission
    identity['original_dispatch_clock'] = clock
    return identity


class DriveMailbox:
    """Original Can folder, small immutable files and full byte readback.

    No local shared filesystem assumption. Metadata/media ambiguity is retained
    as UNKNOWN; write intent records exact provider file ID before mutation.
    """
    def __init__(self, api, parent_id, channel, journal):
        if not re.fullmatch('[A-Za-z0-9_-]+', parent_id) or not re.fullmatch('[a-f0-9]{64}', channel):
            raise ValueError('Pinned existing namespace and channel required')
        self.api, self.parent, self.channel = api, parent_id, channel
        self.journal = Path(journal); self.journal.mkdir(parents=True, exist_ok=True)

    def put(self, value, deadline):
        raw = encode(value); digest = hashlib.sha256(raw).hexdigest()
        file_id = bounded(self.api.new_id, deadline)
        write(self.journal/(file_id+'.intent.json'), dict(file_id=file_id, sha256=digest,
            channel=self.channel, status='UNKNOWN_UNTIL_FULL_READBACK'))
        def upload():
            response = self.api.request('POST', API+'files', json=dict(id=file_id,
                name='can-owner027-'+value['kind']+'-'+value['nonce'], parents=[self.parent],
                mimeType='application/json', appProperties=dict(can_owner027=self.channel)))
            response.close()
            response = self.api.request('PATCH', UPLOAD+file_id, params={'uploadType':'media'},
                headers={'Content-Type':'application/json'}, data=raw)
            response.close()
            output = io.BytesIO()
            self.api.verify_bytes(file_id, digest, len(raw), output)
            if output.getvalue() != raw:
                raise ValueError('Mailbox readback differs')
            return dict(file_id=file_id, sha256=digest, bytes=len(raw),
                evidence_reference='drive:'+file_id)
        result = bounded(upload, deadline)
        write(self.journal/(file_id+'.committed.json'), result)
        return result

    def list(self, deadline):
        def fetch():
            response = self.api.request('GET', API+'files', params={
                'q':f"'{self.parent}' in parents and trashed = false and appProperties has {{ key='can_owner027' and value='{self.channel}' }}",
                'fields':'nextPageToken,files(id,size,sha256Checksum,parents,appProperties)', 'pageSize':100})
            try:
                page = response.json()
            finally:
                response.close()
            if page.get('nextPageToken'):
                raise ValueError('Mailbox truncated; no guessed result')
            rows = []
            for meta in page.get('files', []):
                if (self.parent not in meta.get('parents', []) or
                    meta.get('appProperties', {}).get('can_owner027') != self.channel):
                    raise ValueError('Mailbox namespace mismatch')
                size = int(meta['size'])
                if size == 0:  # metadata created but upload still in flight
                    continue
                if size > LIMIT or size < 0 or not meta.get('sha256Checksum'):
                    raise ValueError('Mailbox size/checksum missing')
                output = io.BytesIO()
                self.api.verify_bytes(meta['id'], meta['sha256Checksum'], size, output)
                raw = output.getvalue()
                if len(raw) != size:
                    raise ValueError('Mailbox byte count differs')
                rows.append(dict(value=json.loads(raw), evidence_reference='drive:'+meta['id']))
            return rows
        return bounded(fetch, deadline)


def same(value, binding):
    return all(value.get(key) == binding[key] for key in binding)


class VMController:
    """cloud026 release_controller. A fresh challenge proves external response."""
    def __init__(self, binding, mailbox, *, poll_seconds=5):
        self.binding, self.mailbox = binding, mailbox
        self.poll_seconds = poll_seconds
        self.owner = None

    def exchange(self, kind, deadline, outcome=None):
        nonce = uuid.uuid4().hex
        value = dict(self.binding, kind=kind, nonce=nonce, created_at_epoch=time.time())
        if outcome is not None:
            value['outcome'] = outcome
        if self.owner:
            value['external_owner_id'] = self.owner
        transport = self.mailbox.put(value, deadline)
        while time.time() < deadline-1:
            rows = self.mailbox.list(deadline)
            replies = [r for r in rows if r['value'].get('kind') == kind+'_ACK'
                       and r['value'].get('nonce') == nonce]
            if len(replies) > 1:
                raise ValueError('Ambiguous external owners')
            if replies:
                row = replies[0]; reply = row['value']
                if (not same(reply, self.binding) or not reply.get('external_owner_id') or
                    reply.get('status') != ('EXACT_SESSION_EXTERNAL_OWNER_BOUND' if kind == 'PREPARE'
                                             else 'EXACT_SESSION_CLOSEOUT_REQUEST_ACCEPTED') or
                    reply.get('request_reference') != transport['evidence_reference'] or
                    not value['created_at_epoch'] <= reply.get('observed_at_epoch', 0) <= time.time()+5 or
                    (self.owner and reply['external_owner_id'] != self.owner)):
                    raise ValueError('External owner challenge identity mismatch')
                self.owner = reply['external_owner_id']
                return dict(reply, evidence_reference=row['evidence_reference'])
            time.sleep(min(self.poll_seconds, max(0, deadline-time.time()-1)))
        raise TimeoutError('External owner not responding; persisted request remains UNKNOWN')

    def validate(self, contract, digest):
        for key in ('endpoint', 'release_trigger_epoch', 'hard_deadline_epoch'):
            if contract[key] != self.binding[key]:
                raise ValueError('Bound contract changed')
        if digest != self.binding['contract_sha256']:
            raise ValueError('Bound digest changed')

    def prepare(self, *, base, contract, contract_sha256):
        self.validate(contract, contract_sha256)
        return self.exchange('PREPARE', contract['restore_deadline_epoch'])

    def request_closeout(self, *, base, contract, contract_sha256, outcome):
        self.validate(contract, contract_sha256)
        return self.exchange('CLOSEOUT', contract['hard_deadline_epoch'], outcome)


class RemoteVMController:
    """VM entry when response identity is not yet available at package creation.

    Root starts the owner with actual SaveKernel response. The VM fetches it via
    the original Drive folder using a fresh challenge on the contract channel.
    """
    def __init__(self, api, parent_id, *, poll_seconds=5):
        self.api, self.parent_id, self.poll_seconds = api, parent_id, poll_seconds
        self.controller = None

    def discover(self, base, contract, digest, deadline):
        mailbox = DriveMailbox(self.api, self.parent_id, digest, Path(base)/'owner027_mailbox')
        nonce = uuid.uuid4().hex
        value = dict(kind='DISCOVER', nonce=nonce, channel=digest, contract_sha256=digest,
                     endpoint=contract['endpoint'], created_at_epoch=time.time())
        request = mailbox.put(value, deadline)
        while time.time() < deadline-1:
            replies = [row for row in mailbox.list(deadline) if
                row['value'].get('kind') == 'DISCOVER_ACK' and row['value'].get('nonce') == nonce]
            if len(replies) > 1:
                raise ValueError('Ambiguous binding owners')
            if replies:
                reply = replies[0]['value']
                binding = bind(reply['original_submission'], reply['original_dispatch_clock'], contract, digest)
                if (not same(reply, binding) or not reply.get('external_owner_id') or
                    reply.get('request_reference') != request['evidence_reference'] or
                    not value['created_at_epoch'] <= reply.get('observed_at_epoch', 0) <= time.time()+5):
                    raise ValueError('Actual submission discovery binding mismatch')
                write(Path(base)/'DISCOVERED_BINDING027.json', replies[0])
                self.controller = VMController(binding, mailbox, poll_seconds=self.poll_seconds)
                self.controller.owner = reply['external_owner_id']
                return self.controller
            time.sleep(min(self.poll_seconds, max(0, deadline-time.time()-1)))
        raise TimeoutError('Actual submission binding unavailable; no fabricated receipt')

    def prepare(self, *, base, contract, contract_sha256):
        controller = self.controller or self.discover(base, contract, contract_sha256, contract['restore_deadline_epoch'])
        return controller.prepare(base=base, contract=contract, contract_sha256=contract_sha256)

    def request_closeout(self, *, base, contract, contract_sha256, outcome):
        controller = self.controller or self.discover(base, contract, contract_sha256, contract['hard_deadline_epoch'])
        return controller.request_closeout(base=base, contract=contract, contract_sha256=contract_sha256, outcome=outcome)


STATUS_CODE = """import json,sys
from research.kaggle_adapter_20261024.account import authenticated_api
print(json.dumps(authenticated_api().kernels_status(sys.argv[1]).to_dict()))
"""
OUTPUT_CODE = """import contextlib,io,json,sys
from research.kaggle_adapter_20261024.account import authenticated_api
with contextlib.redirect_stdout(io.StringIO()):
 files,token=authenticated_api().kernels_output(sys.argv[1],path=sys.argv[2],quiet=True,
  file_pattern=r'^can_reset_successor_20261028_001/(CLOSEOUT_REQUEST026|RESOURCE_RELEASE_PENDING026|BOOTSTRAP_FAILURE026|RELEASE_UNKNOWN026)[.]json$')
if token: raise ValueError('Output pagination incomplete')
print(json.dumps({'status':'OUTPUT_RETRIEVED_NOT_RELEASE_PROOF','files':files}))
"""


class KaggleReadOnly:
    def __init__(self, *, interpreter, cwd, runner=subprocess.run):
        # WSL may use /mnt/c/.../python.exe with an explicit C:\\... project cwd.
        # The owner interpreter need not have the Kaggle SDK installed.
        if not Path(interpreter).is_absolute() or not Path(interpreter).is_file():
            raise ValueError('Explicit existing provider interpreter required')
        if not (Path(cwd).is_absolute() or re.match(r'^[A-Za-z]:[\\/]', cwd)):
            raise ValueError('Explicit absolute provider project cwd required')
        self.interpreter, self.cwd, self.runner = str(interpreter), str(cwd), runner

    def provider_path(self, path):
        path = str(Path(path).resolve())
        if self.interpreter.lower().endswith('.exe'):
            match = re.fullmatch(r'/mnt/([a-z])/(.*)', path)
            if not match:
                raise ValueError('Windows provider output requires a WSL mounted Windows path')
            return match[1].upper()+':\\'+match[2].replace('/', '\\')
        return path

    def operation(self, code, args, deadline):
        # Same isolated bounded query pattern as Objective017 observe.operation.
        wrapper = 'import os,sys\nos.chdir(sys.argv.pop(1));sys.path.insert(0,os.getcwd())\n'+code
        result = self.runner([self.interpreter, '-B', '-c', wrapper, self.cwd, *map(str, args)],
            capture_output=True, text=True, timeout=remaining(deadline))
        if result.returncode:
            raise RuntimeError('Provider read-only operation unknown')
        if len(result.stdout) > LIMIT:
            raise ValueError('Bounded response exceeded')
        return json.loads(result.stdout)

    def status(self, binding, deadline):
        exact = binding['submission_id']+'/'+binding['submission_version']
        return dict(queried_ref=exact, response=self.operation(STATUS_CODE, [exact], deadline))

    def outputs(self, binding, destination, deadline):
        exact = binding['submission_id']+'/'+binding['submission_version']
        return self.operation(OUTPUT_CODE, [exact, self.provider_path(destination)], deadline)


def observed_status(provider, binding, deadline):
    row = provider.status(binding, deadline)
    if row.get('queried_ref') != binding['submission_id']+'/'+binding['submission_version']:
        raise ValueError('Exact version status query evidence required')
    status = str(row['response'].get('status', '')).upper()
    if status not in TERMINAL | {'RUNNING', 'QUEUED'}:
        raise ValueError('Unrecognized provider status remains UNKNOWN')
    return row, status


def run_owner(binding, mailbox, provider, destination, *, poll_seconds=15):
    """Finite external process; durable request ACK and exact-version observation.

    Terminal proves batch termination only. CPU resource reclamation remains
    unconfirmed until separately qualified provider evidence is available.
    """
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=False)
    owner = uuid.uuid4().hex
    write(destination/'OWNER.json', dict(binding, external_owner_id=owner, pid=os.getpid(),
        status='EXTERNAL_PROCESS_STARTED_NOT_VM_BINDING', started_at_epoch=time.time()))
    deadline = binding['hard_deadline_epoch']
    seen = set(); terminal = None; requested = False
    error = None
    while time.time() < deadline-1:
        try:
            for message in mailbox.list(deadline):
                value = message['value']; nonce = value.get('nonce', '')
                if value.get('kind') not in ('DISCOVER', 'PREPARE', 'CLOSEOUT') or message['evidence_reference'] in seen:
                    continue
                if value['kind'] == 'DISCOVER':
                    if (value.get('channel') != binding['channel'] or
                        value.get('contract_sha256') != binding['contract_sha256'] or
                        value.get('endpoint') != binding['endpoint'] or
                        not re.fullmatch('[a-f0-9]{32}', nonce)):
                        raise ValueError('Discovery contract mismatch')
                    write(destination/(nonce+'.request.json'), message)
                    mailbox.put(dict(binding, kind='DISCOVER_ACK', nonce=nonce,
                        external_owner_id=owner, request_reference=message['evidence_reference'],
                        observed_at_epoch=time.time()), deadline)
                    seen.add(message['evidence_reference'])
                    continue
                if not same(value, binding) or not re.fullmatch('[a-f0-9]{32}', nonce):
                    raise ValueError('Mailbox request binding mismatch')
                if value.get('external_owner_id') not in (None, owner):
                    raise ValueError('Request addressed to another owner')
                if value['kind'] == 'PREPARE':
                    row, status = observed_status(provider, binding, deadline)
                    if status in TERMINAL:
                        raise ValueError('Original batch already terminal; no new prepare')
                    write(destination/(nonce+'.provider.json'), row)
                # ACK follows local fsync. No claim of release is emitted.
                write(destination/(nonce+'.request.json'), message)
                reply = dict(binding, kind=value['kind']+'_ACK', nonce=nonce,
                    external_owner_id=owner, request_reference=message['evidence_reference'],
                    observed_at_epoch=time.time(), status=('EXACT_SESSION_EXTERNAL_OWNER_BOUND'
                    if value['kind'] == 'PREPARE' else 'EXACT_SESSION_CLOSEOUT_REQUEST_ACCEPTED'))
                mailbox.put(reply, deadline)
                seen.add(message['evidence_reference'])
                requested |= value['kind'] == 'CLOSEOUT'
            if requested or time.time() >= binding['release_trigger_epoch']:
                row, status = observed_status(provider, binding, deadline)
                with (destination/'OBSERVATIONS.jsonl').open('ab') as stream:
                    stream.write(encode(dict(observed_at_epoch=time.time(), provider=row))+b'\n'); stream.flush()
                if status in TERMINAL:
                    terminal = row
                    write(destination/'TERMINAL.json', row)
                    try:
                        output = provider.outputs(binding, destination/'output', deadline)
                        write(destination/'DOWNLOAD.json', output)
                    except Exception as exc:
                        write(destination/'DOWNLOAD_UNKNOWN.json', {'error_type':type(exc).__name__})
                    break
        except Exception as exc:
            error = type(exc).__name__
            # Ambiguous writes are never automatically replayed.
            break
        time.sleep(min(poll_seconds, max(0, deadline-time.time()-1)))
    result = dict(binding, external_owner_id=owner, status='RESOURCE_RELEASE_UNCONFIRMED',
        same_version_terminal_observed=terminal is not None, closeout_request_received=requested,
        resource_release_verified=False, error_type=error, automatic_replay=False,
        manual_action='Open task_url; select this exact saved version, inspect its run; if still running use the web Cancel/Stop action. Verify terminal state and provider resource release separately. Do not create an interactive session.')
    write(destination/'RETURN.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('submission', 'dispatch-clock', 'contract', 'contract-sha256',
                 'drive-source', 'drive-source-sha256', 'namespace', 'namespace-sha256',
                 'token-file', 'destination', 'provider-python', 'provider-cwd'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    if sys.platform != 'linux':
        raise ValueError('Dedicated Linux owner required for bounded Drive isolation')
    def pinned(path, digest):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError('Pinned input changed')
    pinned(args.contract, args.contract_sha256)
    pinned(args.drive_source, args.drive_source_sha256)
    pinned(args.namespace, args.namespace_sha256)
    namespace = read(args.namespace)
    if namespace.get('line') != 'can' or namespace.get('schema') != 'doastra.drive.namespace.v1':
        raise ValueError('Original Can namespace only')
    binding = bind(read(args.submission), read(args.dispatch_clock), read(args.contract), args.contract_sha256)
    remaining(binding['hard_deadline_epoch'])
    provider = KaggleReadOnly(interpreter=args.provider_python, cwd=args.provider_cwd)
    spec = importlib.util.spec_from_file_location('can_original_drive', args.drive_source)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    api = module.DriveAPI(module.ShortAuth(args.token_file))
    destination = Path(args.destination)
    mailbox = DriveMailbox(api, namespace['parent_id'], binding['channel'], destination.parent/(destination.name+'_mailbox'))
    run_owner(binding, mailbox, provider, destination)


if __name__ == '__main__':
    main()
