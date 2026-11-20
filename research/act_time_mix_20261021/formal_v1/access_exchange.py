"""MX closed-boundary access exchange primitives for the existing host loop.

No polling, OAuth, allocation or alternate client is created here. The caller
supplies its owned Contents transport and original Store/ShortAuth probe.
"""
import hashlib
import json
import os
from pathlib import Path
import time
import math
from research.pusht_act_pool_20261021.portable_unit.manifest import atomic, read, sha


def identity(request, expected):
    for key in ('request_id','endpoint','contract_sha256','namespace_parent_id','previous_slot_sha256'):
        if request.get(key)!=expected.get(key) or not request.get(key):
            raise ValueError('Access exchange identity differs: '+key)
    b=request['boundary']
    if b.get('unit_open') is not False or type(b.get('pending_objects')) is not int or b['pending_objects']!=0 or b.get('scientific_write_inflight') is not False:
        raise ValueError('Closed committed boundary required')
    if not isinstance(b.get('unit_id'),str) or not b['unit_id']:
        raise ValueError('Exact closed unit required')
    if request['namespace_parent_id']!='1iR13YCRiZvHKdyEZzdFmTC0pwkWOGKHI':
        raise ValueError('MX namespace required')


def credential(raw, checksum, size, minimum, now):
    if len(raw)!=size or hashlib.sha256(raw).hexdigest()!=checksum:
        raise ValueError('Actual credential bytes differ')
    value=json.loads(raw)
    if set(value)!={'access_token','expires_at_epoch','scopes'} or not value['access_token']:
        raise ValueError('Access-only exact schema required')
    if (type(minimum) not in (int,float) or not math.isfinite(minimum) or not 120<=minimum<=3500
            or type(value['expires_at_epoch']) not in (int,float) or not math.isfinite(value['expires_at_epoch'])
            or value['expires_at_epoch']<now+minimum):
        raise ValueError('Actual credential validity insufficient')
    return value['expires_at_epoch']


def replace_slot(path, raw):
    path=Path(path);temporary=path.with_name(path.name+'.promotion.tmp')
    with temporary.open('xb') as out:
        out.write(raw);out.flush();os.fsync(out.fileno())
    os.replace(temporary,path)


def worker_offer(request, offer, expected, active_slot, candidate, evidence, probe, now=None):
    """Probe uses the same original ShortAuth/client after its file is promoted."""
    now=time.time() if now is None else now
    identity(request,expected);identity(offer,expected)
    if offer['boundary']!=request['boundary'] or offer['minimum']!=request['minimum']:
        raise ValueError('Offer boundary/minimum differs')
    active_slot,candidate,evidence=Path(active_slot),Path(candidate),Path(evidence)
    evidence.resolve().relative_to(active_slot.parent.resolve())
    if sha(active_slot)!=request['previous_slot_sha256']:
        raise ValueError('Worker active slot changed')
    raw=candidate.read_bytes()
    expiry=credential(raw,offer['candidate_sha256'],offer['candidate_bytes'],offer['minimum'],now)
    if expiry!=offer['expires_at_epoch']:
        raise ValueError('Offer expiry differs from actual bytes')
    evidence.mkdir(parents=True,exist_ok=False)
    atomic(evidence/'INTENT.json',dict(request=request,offer=offer))
    # Evidence belongs to the existing worker-private tree; never public output.
    with (evidence/'previous_access.json').open('xb') as out:
        out.write(active_slot.read_bytes());out.flush();os.fsync(out.fileno())
    replace_slot(active_slot,raw)
    result=probe(request['request_id'])
    if result.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or result.get('parent_id')!=request['namespace_parent_id'] or result.get('line')!='mx01':
        raise ValueError('Original-client MX probe not verified; activation UNKNOWN')
    active=dict(offer,status='ACTIVE_PENDING_CONTROLLER_CONFIRM',probe=result,active_sha256=sha(active_slot))
    atomic(evidence/'ACTIVE.json',active)
    return active


def worker_confirm(confirm, expected, evidence):
    evidence=Path(evidence);active=read(evidence/'ACTIVE.json')
    identity(confirm,expected)
    if confirm.get('active_sha256')!=active['active_sha256'] or confirm.get('probe')!=active['probe'] or confirm.get('status')!='CONTROLLER_CONFIRM':
        raise ValueError('Controller confirmation differs')
    terminal=dict(active,status='WORKER_CONFIRMED_CLOSED_BOUNDARY')
    atomic(evidence/'TERMINAL.json',terminal)
    return terminal


def host_promote(request, active, terminal, downloaded_active, guard_slot, verify_probe, verify_acl, now=None):
    """Call only after owned Contents roundtrip and matching worker terminal."""
    now=time.time() if now is None else now
    identity(active,request);identity(terminal,request)
    if active.get('status')!='ACTIVE_PENDING_CONTROLLER_CONFIRM' or terminal.get('status')!='WORKER_CONFIRMED_CLOSED_BOUNDARY':
        raise ValueError('Worker activation/terminal missing')
    if any(active.get(k)!=terminal.get(k) for k in ('active_sha256','probe','candidate_sha256','candidate_bytes','expires_at_epoch','minimum')):
        raise ValueError('Activation and terminal differ')
    raw=Path(downloaded_active).read_bytes()
    expiry=credential(raw,active['active_sha256'],active['candidate_bytes'],active['minimum'],now)
    if expiry!=active['expires_at_epoch'] or active['active_sha256']!=active['candidate_sha256']:
        raise ValueError('Downloaded actual slot differs')
    guard_slot=Path(guard_slot)
    if sha(guard_slot)!=request['previous_slot_sha256']:
        raise ValueError('Host guard previous slot changed')
    # Callback performs an independent full provider byte/hash verification.
    if verify_probe(active['probe'])!=active['probe']['bytes']:
        raise ValueError('Independent probe readback incomplete')
    verify_acl(guard_slot);verify_acl(guard_slot.parent)
    replace_slot(guard_slot,raw)
    verify_acl(guard_slot)
    if sha(guard_slot)!=active['active_sha256']:
        raise ValueError('Guard promotion readback mismatch')
    return dict(status='NEXT_UNIT_ACCESS_READY',request_id=request['request_id'],
                guard_active_sha256=sha(guard_slot),expires_at_epoch=expiry,provider_lease=None)
