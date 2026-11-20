"""Explicit dead-host takeover: collect original output and release exact VM once.

No allocation, cloud execution, credential refresh or training replay. An
uncertain release request can only be reconciled by subsequent inventory GETs.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit
import uuid

from research.pusht_vm_loss_recovery_20261024 import recovery_host as host
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha
from scripts.colab_maintenance_20261021.runtime.lifecycle_v2 import _revision, process_observation
from scripts.colab_maintenance_20261021.runtime.capture import protect
from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import load_sdk, make_client
from scripts.colab_cli_20261020.m2_v4.owner_identity import identity


def audit_original(run, binding, ticket, b, observe=process_observation):
    intent, before = _revision(run, b['owner_thread'], b['scientific_task_id'])
    owned = read(run/'BINDING.json')
    for key in ('owner_thread','run_id','notebook_uuid','controller','contract_sha256','ticket_sha256'):
        if owned[key] != intent[key]: raise ValueError('Original creation identity differs')
    if owned['contract_sha256'] != sha(binding) or owned['ticket_sha256'] != sha(ticket):
        raise ValueError('Original admission differs')
    guard = read(run/'guard/OWNER.json')
    child = read(run/'guard/CONTROLLER_STARTED.json')['child']
    if guard != owned['controller']: raise ValueError('Original guard differs')
    observations = [observe(v) for v in (guard, child)]
    require_dead(observations)
    proof = owned['capture']; raw = Path(proof['private_path']).read_bytes()
    if len(raw) != proof['bytes'] or hashlib.sha256(raw).hexdigest() != proof['sha256']:
        raise ValueError('Original SDK capture differs')
    if json.loads(raw)['endpoint'] != owned['endpoint'] or owned['endpoint'] in before:
        raise ValueError('No exact originally new endpoint proof')
    return owned, guard, child, observations


def require_dead(observations):
    if len(observations) != 2 or any(v['status'] not in ('ABSENT','IDENTITY_MISMATCH') for v in observations):
        raise ValueError('Prior controller may still own this run')


class ReleaseOnly:
    def __init__(self, request, endpoint):
        self.request, self.endpoint, self.posts = request, endpoint, 0

    def __call__(self, method, url, **kwargs):
        parsed = urlsplit(url)
        if method.upper() not in ('GET', 'POST'): raise ValueError('Unsupported recovery method')
        if method.upper() == 'POST':
            if (parsed.scheme != 'https' or parsed.netloc != 'colab.research.google.com'
                    or parsed.path != '/tun/m/unassign/'+self.endpoint or self.posts):
                raise ValueError('Only one original endpoint release permitted')
            self.posts += 1
        return self.request(method, url, **kwargs)


def recover(binding, ticket, sdk_credential, *, release=False, wait=False):
    b, _, _ = host.validate(binding, ticket, require_access=False)
    run = Path(b['run_dir'])
    owned, guard, child, observations = audit_original(run, binding, ticket, b)
    sdk_path = Path(sdk_credential).resolve(); sdk_path.relative_to(host.ROOT)
    sdk = read(sdk_path)
    if datetime.fromisoformat(sdk['expiry'].replace('Z','+00:00')).timestamp() <= time.time()+300:
        raise ValueError('Fresh explicit SDK snapshot required')
    # Numbered exclusive attempt directories preserve dead-owner records and
    # prevent concurrent takers choosing the same next slot.
    me = identity(os.getpid())
    previous = sorted(run.glob('recovery[0-9][0-9][0-9]'))
    for attempt in previous:
        require_dead([process_observation(read(attempt/'OWNER.json')),
                      dict(status='ABSENT')])
    out = run/('recovery'+str(len(previous)+1).zfill(3)); out.mkdir(exist_ok=False)
    atomic(out/'OWNER.json', me)
    private = out/'.private'; private.mkdir(); protect(private)
    atomic(out/'HANDOFF.json', dict(previous_guard=guard, previous_child=child, new_owner=me,
        observations=observations, endpoint=owned['endpoint'], notebook_uuid=owned['notebook_uuid'],
        original_records_preserved=True, source_sha256=sha(__file__), original_exit_cause='UNKNOWN'))
    if (run/'RECOVERY_RELEASE_REQUEST.json').exists() or list(run.glob('release_*/REQUEST.json')):
        # Never repeat an uncertain control POST. Only inventory reconciliation.
        api = make_client(sdk_path)
        absent = all(v.endpoint != owned['endpoint'] for v in api.list_assignments())
        result = dict(status='RELEASE_CONFIRMED' if absent else 'RELEASE_UNKNOWN',
                      endpoint=owned['endpoint'], control_POSTs=0, observed_epoch=time.time())
        atomic(out/'RELEASE_RECONCILIATION.json', result)
        return result
    if not (run/'COMPUTE_DISPATCH_INTENT.json').is_file():
        raise ValueError('Recovery requires original dispatch evidence; missing is UNKNOWN')
    # Reconnect using original sessions, but do not call ConfirmingContents:
    # its exclusive bootstrap-upload directory already exists on first launch.
    live = host.Live(dict(b, sdk_credential_path=str(sdk_path), project_root=str(host.ROOT)))
    live.setup(Path(b['private_dir']), closeout_only=True)
    from colab_cli.client import Assignment, Variant, Accelerator, Shape
    from colab_cli.state import SessionState
    current = live.client._get_assignment(uuid.UUID(owned['notebook_uuid']), variant=Variant.GPU,
                                          accelerator=Accelerator.T4, shape=Shape(0))
    if not isinstance(current, Assignment) or current.endpoint != owned['endpoint']:
        raise ValueError('Original UUID does not resolve to exact endpoint')
    matches = [v for v in live.client.list_assignments() if v.endpoint == owned['endpoint']]
    if len(matches)!=1 or matches[0].accelerator!=Accelerator.T4 or matches[0].machine_shape!=Shape(0):
        raise ValueError('Original endpoint hardware differs')
    proxy = current.runtime_proxy_info
    # Keep refreshed proxy credentials isolated from the original session store.
    session = SessionState(name=b['alias'],endpoint=owned['endpoint'],token=proxy.token,url=proxy.url,
        token_expires_at=proxy.expires_at(),variant='GPU',accelerator='T4',machine_shape=matches[0].machine_shape.name)
    atomic(private/'REFRESHED_SESSION.json',session.model_dump(mode='json'))
    atomic(out/'EXACT_UUID_GET.json',dict(endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],
        accelerator='T4',shape=0,epoch=time.time(),original_session_store_unchanged=True))
    client = host.base.original.ReadbackLiveV6.contents(live, session)
    from research.pusht_host_repair_20261024.proxy_renew import RefreshingContents, original_proxy
    def refresh_original():
        return original_proxy(live.client,owned,b,lambda value:host.base.original.ReadbackLiveV6.contents(live,value))
    def proxy_event(value):
        atomic(out/('PROXY_RENEWAL_'+str(value['generation'])+'.json'),value)
    client=RefreshingContents(client,session.token_expires_at.timestamp(),owned['endpoint'],refresh_original,proxy_event)

    remote = read(run/'REMOTE_BINDING.json')
    context = {k:remote[k] for k in ('task_id','endpoint','notebook_uuid','source_packet_sha256')}
    if (context != dict(task_id=host.TASK, endpoint=owned['endpoint'], notebook_uuid=owned['notebook_uuid'],
                        source_packet_sha256=b['source_packet_sha256'])
            or remote['base'] != (b['job_config'].get('original_base') or '/content/formal_act_'+owned['notebook_uuid'].replace('-',''))):
        raise ValueError('Original remote context differs')
    if wait:
        # Continue only the original observer/credential service. The remote
        # launcher remains the sole compute owner; there is no execute call.
        exchange=host.make_exchange(b,client,remote['base'],Path(b['private_dir']),context,restore=True)
        sequence=0
        while True:
            sequence+=1; errors=[]
            failure=None
            try:
                error_path=private/('RETURN_ERROR_'+str(sequence)+'.json')
                client.download(remote['base']+'/RETURN_ERROR.json',str(error_path))
                failure=read(error_path)
            except Exception as exc: errors.append(dict(operation='RETURN_ERROR',error_type=type(exc).__name__))
            if failure is not None:
                if any(failure.get(k)!=v for k,v in context.items()): raise ValueError('Foreign return failure')
                atomic(out/'ORIGINAL_RETURN_ERROR.json',failure)
                raise RuntimeError('Original cloud metadata return failed; preserve VM')
            try:
                ready=private/('RETURN_READY_'+str(sequence)+'.json')
                client.download(remote['base']+'/RETURN_READY.json',str(ready))
                if any(read(ready).get(k)!=v for k,v in context.items()): raise ValueError('Foreign ready marker')
                break
            except FileNotFoundError: pass
            except Exception as exc: errors.append(dict(operation='RETURN_READY',error_type=type(exc).__name__))
            try: exchange.tick()
            except Exception as exc: errors.append(dict(operation='EXCHANGE',error_type=type(exc).__name__))
            state=None
            try:
                state_path=private/('STATE_'+str(sequence)+'.json')
                client.download(remote['base']+'/STATE.json',str(state_path));state=read(state_path)
            except Exception as exc:errors.append(dict(operation='STATE',error_type=type(exc).__name__))
            atomic(out/('OBSERVATION_'+str(sequence)+'.json'),dict(errors=errors,state=state,epoch=time.time(),cloud_failure_inferred=False))
            if (run/'STOP').exists() and not (out/'STOP_UPLOADED.json').exists():
                (private/'STOP').touch();client.upload(str(private/'STOP'),remote['base']+'/STOP')
                atomic(out/'STOP_UPLOADED.json',dict(epoch=time.time()))
            # Actual transport expiry bounds this observer, not scientific work.
            client.ensure()  # Same UUID GET; no assignment or cloud-work replay
            time.sleep(15)
    host.collect_closed(client, remote['base'], context, out, private)
    if not host.safe_release(run, b, evidence=out): raise ValueError('Closed durable evidence not established')
    if not release: return dict(status='CLOSED_EVIDENCE_VERIFIED_NOT_RELEASED', evidence=str(out))
    # Actual release uses the same supported SDK and explicit token route as
    # the successful B1 dead-guard handoff; no lifecycle liveness monkeypatch.
    load_sdk()
    from colab_cli.client import Assignment, Variant, Accelerator, Shape
    account = host.base.transport.plain_session()
    account.headers['Authorization'] = 'Bearer '+sdk['token']
    restricted = ReleaseOnly(account.request, owned['endpoint']); account.request = restricted
    api = make_client(http_session=account, allow_post=True)
    try:
        current = api._get_assignment(uuid.UUID(owned['notebook_uuid']), variant=Variant.GPU,
                                      accelerator=Accelerator.T4, shape=Shape(0))
        if not isinstance(current, Assignment) or current.endpoint != owned['endpoint']:
            raise ValueError('Original UUID no longer resolves to exact endpoint')
        require_dead([process_observation(v) for v in (guard, child)])
        if not host.safe_release(run, b, evidence=out): raise ValueError('Release evidence changed')
        atomic(run/'RECOVERY_RELEASE_REQUEST.json', dict(**context, epoch=time.time(), maximum_control_POSTs=1))
        error = None
        try: api.unassign(owned['endpoint'])
        except Exception as exc: error = type(exc).__name__
        absent = all(v.endpoint != owned['endpoint'] for v in api.list_assignments())
        result = dict(status='RELEASE_CONFIRMED' if absent else 'RELEASE_UNKNOWN', **context,
                      control_POSTs=restricted.posts, error_type=error, observed_epoch=time.time())
        atomic(run/'RECOVERY_RELEASE_RESULT.json', result)
        return result
    finally:
        account.close()


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--binding',required=True); p.add_argument('--ticket',required=True)
    p.add_argument('--sdk-credential',required=True); p.add_argument('--release',action='store_true'); p.add_argument('--wait',action='store_true')
    a=p.parse_args(); print(json.dumps(recover(a.binding,a.ticket,a.sdk_credential,release=a.release,wait=a.wait)))
