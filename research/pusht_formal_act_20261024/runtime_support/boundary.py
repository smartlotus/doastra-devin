"""DATA192 complete-object access exchange; immutable offers, explicit CONFIRM.

Host alone invokes S. VM selection does not permit work until host independently
reads the activation proof and confirms the exact slot and actual expiry.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import time
import uuid
try:
    from .download import save, sha
except ImportError:
    from download import save, sha

SCOPES = {'https://www.googleapis.com/auth/drive.readonly', 'https://www.googleapis.com/auth/drive.file'}
REQUIRED = 1200  # 480s object bound + 600s save reserve, with transfer margin.


def read(p): return json.loads(Path(p).read_bytes())


def credential(path, digest, reserve):
    if sha(path) != digest: raise ValueError('Credential full-byte SHA differs')
    v = read(path)
    if (set(v) != {'access_token', 'expires_at_epoch', 'scopes'} or not v['access_token'] or
            set(v['scopes']) != SCOPES or type(v['expires_at_epoch']) not in (int, float) or
            not math.isfinite(v['expires_at_epoch']) or v['expires_at_epoch'] <= time.time() + reserve):
        raise ValueError('Access-only credential lifetime/schema differs')
    return v


def match(value, context, rid):
    if any(value.get(k) != v for k, v in context.items()) or value.get('request_id') != rid:
        raise ValueError('Foreign access exchange')


def project(source, target):
    target = Path(target); tmp = target.with_name(target.name + '.' + uuid.uuid4().hex)
    with tmp.open('xb') as f:
        f.write(Path(source).read_bytes()); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, target)


class WorkerBoundary:
    def __init__(self, base, context, probe, *, wait_seconds=180):
        self.base = Path(base); self.context = context; self.probe = probe
        self.wait_seconds = wait_seconds; self.sequence = 0; self.inflight = False
        self.closeout_only = False  # Existing exchange drains under original timeout after STOP; caller forbids new compute.
        self.access = self.base / 'private/access.json'

    def ensure(self, *, force=False):
        previous = self.access.read_bytes()
        try:
            return self._ensure(force=force)
        except Exception:
            rollback = self.base / 'private' / ('rollback_' + uuid.uuid4().hex + '.json')
            with rollback.open('xb') as f:
                f.write(previous); f.flush(); os.fsync(f.fileno())
            project(rollback, self.access)
            raise

    def _ensure(self, *, force=False):
        if self.inflight: raise ValueError('No credential switch during IO/compute')
        current = read(self.access)
        if not force and current['expires_at_epoch'] > time.time() + REQUIRED:
            return current
        self.sequence += 1; rid = 'boundary_' + str(self.sequence)
        request = dict(self.context, request_id=rid, complete_object_boundary=True,
                       io_inflight=False, compute_inflight=False, expires_at_epoch=current['expires_at_epoch'],
                       active_sha256=sha(self.access), requested_epoch=time.time())
        save(self.base / 'ACCESS_REQUEST.json', request)
        end = min(time.time() + self.wait_seconds, current['expires_at_epoch'] - 120)
        offer_path = self.base / ('OFFER_' + rid + '.json')
        while not offer_path.exists():
            if time.time() >= end: raise TimeoutError('OFFER_UNCONFIRMED')
            time.sleep(.2)
        offer = read(offer_path); match(offer, self.context, rid)
        if offer.get('status') != 'OFFERED': raise ValueError('Producer offer refused')
        slot = Path(offer['path']).resolve(); slot.relative_to((self.base / 'private').resolve())
        value = credential(slot, offer['sha256'], REQUIRED)
        if value['expires_at_epoch'] != offer['expires_at_epoch']: raise ValueError('Offer expiry differs')
        # Candidate is selected only inside this closed boundary. On failure,
        # caller must stop; no new object can observe an unconfirmed generation.
        project(slot, self.access)
        proof = self.probe(self.access, rid)
        active = dict(self.context, request_id=rid, status='CANDIDATE_PROBED',
                      sha256=offer['sha256'], expires_at_epoch=value['expires_at_epoch'], proof=proof)
        save(self.base / ('ACTIVE_' + rid + '.json'), active)
        confirm_path = self.base / ('CONFIRM_' + rid + '.json')
        while not confirm_path.exists():
            if time.time() >= end: raise TimeoutError('HOST_CONFIRM_MISSING')
            time.sleep(.2)
        confirm = read(confirm_path); match(confirm, self.context, rid)
        if (confirm.get('status') != 'CONFIRMED' or confirm.get('sha256') != offer['sha256'] or
                confirm.get('expires_at_epoch') != value['expires_at_epoch']):
            raise ValueError('Host CONFIRM differs')
        credential(slot, offer['sha256'], REQUIRED)
        project(slot, self.access)
        save(self.base / ('SELECTED_' + rid + '.json'), dict(active, status='SELECTED_AFTER_CONFIRM'))
        ready_path = self.base / ('READY_' + rid + '.json')
        while not ready_path.exists():
            if time.time() >= end: raise TimeoutError('HOST_PROJECTION_NOT_CONFIRMED')
            time.sleep(.2)
        ready = read(ready_path); match(ready, self.context, rid)
        if ready.get('sha256') != sha(self.access) or ready.get('expires_at_epoch') != value['expires_at_epoch']:
            raise ValueError('Host/VM actual expiry differs')
        return value


class HostBoundary:
    def __init__(self, client, base, private, active_path, context, producer, verify_probe):
        self.client = client; self.base = base; self.private = Path(private)
        self.private.mkdir(parents=True, exist_ok=True)
        self.active_path = Path(active_path); self.context = context
        self.producer = producer; self.verify_probe = verify_probe; self.events = {}

    def receive(self, remote, local):
        self.client.download(self.base + '/' + remote, str(local))
        return read(local)

    def upload(self, local, remote):
        self.client.upload(str(local), self.base + '/' + remote)
        back = self.private / ('UPLOAD_READBACK_' + uuid.uuid4().hex + '.json')
        self.client.download(self.base + '/' + remote, str(back))
        if sha(back) != sha(local): raise ValueError('Mailbox PUT full readback differs')

    def tick(self):
        request = self.receive('ACCESS_REQUEST.json', self.private / 'REQUEST_OBSERVED.json')
        rid = request['request_id']
        if not isinstance(rid, str) or not rid.startswith('boundary_') or not rid[9:].isdigit():
            raise ValueError('Invalid boundary request ID')
        match(request, self.context, rid)
        if (request.get('complete_object_boundary') is not True or request.get('io_inflight') is not False or
                request.get('compute_inflight') is not False): raise ValueError('Atomic boundary required')
        folder = self.private / rid
        if rid not in self.events:
            # Claim before producer; failed or ambiguous event is never replayed.
            folder.mkdir(exist_ok=False); self.events[rid] = 'CLAIMED'
            save(folder / 'REQUEST.json', request)
            if (request.get('active_sha256') != sha(self.active_path) or
                    request.get('expires_at_epoch') != read(self.active_path)['expires_at_epoch'] or
                    not time.time() - 180 <= request.get('requested_epoch', 0) <= time.time() + 5):
                raise ValueError('Prior active identity or request freshness differs')
            audit = self.producer(folder / 'S_AUDIT.json', minimum=3500, force_refresh=False, route_mode='DIRECT')
            if audit['status'] != 'MAINLINE_ACCESS_V2_READY': raise ValueError('S_PRODUCER_NOT_READY')
            source = Path(audit['access_path']); candidate = folder / 'access.json'
            with candidate.open('xb') as f: f.write(source.read_bytes())
            value = credential(candidate, audit['access_sha256'], REQUIRED + 180)
            relative = 'private/access_' + audit['access_sha256'] + '.json'
            self.upload(candidate, relative)
            back = folder / 'VM_SLOT_READBACK.json'
            self.client.download(self.base + '/' + relative, str(back))
            credential(back, audit['access_sha256'], REQUIRED)
            offer = dict(self.context, request_id=rid, status='OFFERED', path=self.base + '/' + relative,
                         sha256=audit['access_sha256'], expires_at_epoch=value['expires_at_epoch'])
            save(folder / 'OFFER.json', offer); self.upload(folder / 'OFFER.json', 'OFFER_' + rid + '.json')
            self.events[rid] = 'OFFERED'
        if self.events[rid] == 'READY': return 'READY'
        if self.events[rid] == 'CONFIRMED':
            terminal = self.receive('SELECTED_' + rid + '.json', folder / 'SELECTED_OBSERVED.json')
            match(terminal, self.context, rid); offer = read(folder / 'OFFER.json')
            if (terminal.get('status') != 'SELECTED_AFTER_CONFIRM' or terminal.get('sha256') != offer['sha256'] or
                    terminal.get('expires_at_epoch') != offer['expires_at_epoch']): raise ValueError('Terminal selection differs')
            credential(folder / 'access.json', offer['sha256'], REQUIRED)
            project(folder / 'access.json', self.active_path)
            ready = dict(self.context, request_id=rid, sha256=offer['sha256'], expires_at_epoch=offer['expires_at_epoch'])
            save(folder / 'READY.json', ready); self.events[rid] = 'READY_INTENT'
            self.upload(folder / 'READY.json', 'READY_' + rid + '.json')
            self.events[rid] = 'READY'
            return 'READY'
        if self.events[rid] != 'OFFERED': raise RuntimeError('FAILED_EVENT_NOT_REPLAYABLE')
        active = self.receive('ACTIVE_' + rid + '.json', folder / 'ACTIVE_OBSERVED.json')
        offer = read(folder / 'OFFER.json'); match(active, self.context, rid)
        if (active.get('status') != 'CANDIDATE_PROBED' or active.get('sha256') != offer['sha256'] or
                active.get('expires_at_epoch') != offer['expires_at_epoch']): raise ValueError('Activation differs')
        self.verify_probe(active['proof'], folder / 'access.json')
        selected_back = folder / 'VM_ACTIVE_SLOT_READBACK.json'
        self.client.download(self.base + '/private/access.json', str(selected_back))
        credential(selected_back, offer['sha256'], REQUIRED)
        credential(folder / 'access.json', offer['sha256'], REQUIRED)
        confirm = dict(self.context, request_id=rid, status='CONFIRMED', sha256=offer['sha256'],
                       expires_at_epoch=offer['expires_at_epoch'])
        save(folder / 'CONFIRM.json', confirm)
        self.events[rid] = 'CONFIRM_INTENT'
        self.upload(folder / 'CONFIRM.json', 'CONFIRM_' + rid + '.json')
        self.events[rid] = 'CONFIRMED'
        return 'CONFIRMED'
