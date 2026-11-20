"""T1 hooks for an existing owner controller; no daemon, VM or run-state writer.

The owner calls tick() at its existing safe-unit/sync events and supplies a
bounded private-file publisher. A failed credential/readback closes admission
to new work. Pending checkpoints can still flush when credentials are valid.
"""
from datetime import timezone
from pathlib import Path
import hashlib
import json
import math
import time
import uuid

from drive_transport import LINES, SCOPES, TransportError, read, save


def finite_positive(value):
    return type(value) in (int,float) and math.isfinite(value) and value>0


def flow_policy(*, now, lease_deadline, unit_seconds, closeout_seconds,
                pending, max_unconfirmed, max_lag_seconds):
    """Use the original ledger's immutable snapshot, never alter its entries."""
    numbers=(now,lease_deadline,unit_seconds,closeout_seconds,max_lag_seconds)
    if not all(finite_positive(v) for v in numbers):
        raise TransportError('Explicit finite time bounds required')
    if type(max_unconfirmed) is not int or max_unconfirmed<1 or not isinstance(pending,list):
        raise TransportError('Explicit pending list and positive generation cap required')
    if any(not isinstance(v,dict) or not isinstance(v.get('id'),str)
           or not finite_positive(v.get('created_epoch')) or v['created_epoch']>now
           for v in pending):
        raise TransportError('Pending snapshot invalid; do not guess queue health')
    if len({v['id'] for v in pending})!=len(pending):
        raise TransportError('Duplicate pending generation IDs')
    age=max((now-v['created_epoch'] for v in pending),default=0)
    if now+unit_seconds+closeout_seconds>lease_deadline:
        reason='LEASE_CLOSEOUT_RESERVE'
    elif age>=max_lag_seconds:
        reason='CLOUD_CONFIRMATION_LAG'
    elif len(pending)>=max_unconfirmed:
        reason='UNCONFIRMED_GENERATION_CAP'
    else:
        reason='WITHIN_FROZEN_BOUNDS'
    return dict(start_new_work=reason=='WITHIN_FROZEN_BOUNDS',reason=reason,
                pending_count=len(pending),oldest_pending_age_seconds=age)


def expiry_epoch(expiry):
    if expiry is None:raise TransportError('Actual credential expiry required')
    return expiry.replace(tzinfo=timezone.utc).timestamp() if expiry.tzinfo is None else expiry.timestamp()


def tick(*, auth, private, line, endpoint, lease_deadline, unit_seconds,
         closeout_seconds, sync_seconds, pending, max_unconfirmed,
         max_lag_seconds, publish, clock=time.time, renew_margin_seconds=300):
    """Return admission and sync decisions; publisher owns remote file transfer.

    publish(path, endpoint=..., deadline_epoch=...) must use the original
    controller's finite transport. Required receipt keys are endpoint,
    remote_sha256 and verified_readback=True. It must publish the file to the
    same private slot that the original VM worker's ShortAuth reads, using its
    verified atomic/double-slot mechanism. This module does not establish that
    cloud publishing or worker integration has been qualified.
    """
    if line not in LINES or not isinstance(endpoint,str) or not endpoint:
        raise TransportError('Exact original line/endpoint binding required')
    if not finite_positive(sync_seconds) or not finite_positive(renew_margin_seconds):
        raise TransportError('Explicit bounded sync and renewal reserve required')
    private=Path(private)
    now=clock()
    decision=flow_policy(now=now,lease_deadline=lease_deadline,unit_seconds=unit_seconds,
        closeout_seconds=closeout_seconds,pending=pending,max_unconfirmed=max_unconfirmed,
        max_lag_seconds=max_lag_seconds)
    decision.update(sync_allowed=False,credential_renewed=False,published_readback=False)
    # Backpressure may prohibit a new unit while allowing the old one to drain.
    needed=(unit_seconds if decision['start_new_work'] else 0)+sync_seconds
    if now+sync_seconds>lease_deadline:
        decision.update(start_new_work=False,reason='NO_TIME_FOR_BOUNDED_SYNC')
        return decision
    slot=private/'short'/('access-'+line+'.json')
    receipt_path=private/'controller_receipts'/(line+'.json')
    minimum=now+needed+renew_margin_seconds
    if slot.exists() and receipt_path.exists():
        try:
            current=read(slot);receipt=read(receipt_path)
            current_hash=hashlib.sha256(slot.read_bytes()).hexdigest()
            if (set(current)=={'access_token','expires_at_epoch','scopes'}
                    and set(SCOPES)<=set(current['scopes']) and current['expires_at_epoch']>minimum
                    and receipt.get('endpoint')==endpoint and receipt.get('remote_sha256')==current_hash
                    and receipt.get('verified_readback') is True):
                decision.update(sync_allowed=True,published_readback=True,
                                credential_expires_at_epoch=current['expires_at_epoch'])
                return decision
        except (OSError,ValueError,KeyError,TypeError):
            pass  # A damaged cache cannot admit work; repair through actual publication below.
    candidate=None
    try:
        token,expiry=auth.bearer()
        if min(expiry_epoch(expiry),now+3600)<=minimum:
            token,expiry=auth.bearer(force=True)
        actual_expiry=min(expiry_epoch(expiry),now+3600)
        if actual_expiry<=minimum:
            raise TransportError('Fresh access credential cannot cover next bounded unit/sync')
        candidate=slot.with_name('.'+slot.name+'.'+uuid.uuid4().hex+'.candidate')
        save(candidate,dict(access_token=token,expires_at_epoch=actual_expiry,scopes=SCOPES))
        checksum=hashlib.sha256(candidate.read_bytes()).hexdigest()
        receipt=publish(candidate,endpoint=endpoint,
                        deadline_epoch=min(lease_deadline,clock()+sync_seconds))
        if (clock()>lease_deadline or not isinstance(receipt,dict)
                or receipt.get('endpoint')!=endpoint or receipt.get('remote_sha256')!=checksum
                or receipt.get('verified_readback') is not True):
            raise TransportError('Credential publication missing exact endpoint/hash/readback')
        # Master refresh and cloud credential publication have separate evidence.
        # This receipt contains no token/URL/provider body.
        candidate.replace(slot)
        save(receipt_path,dict(endpoint=endpoint,remote_sha256=checksum,
            verified_readback=True,published_at_epoch=clock(),expires_at_epoch=actual_expiry))
        decision.update(sync_allowed=True,published_readback=True,credential_renewed=True,
                        credential_expires_at_epoch=actual_expiry)
    except Exception as error:
        decision.update(start_new_work=False,sync_allowed=False,
            reason='CREDENTIAL_RENEWAL_OR_PUBLISH_FAILED',error_type=type(error).__name__)
        # The previous published slot remains; no unverified candidate authorizes work.
    finally:
        if candidate is not None:candidate.unlink(missing_ok=True)
    if clock()+unit_seconds+closeout_seconds>lease_deadline:
        decision.update(start_new_work=False,reason='LEASE_CLOSEOUT_RESERVE')
    return decision
