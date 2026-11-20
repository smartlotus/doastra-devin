"""Small opt-in lifecycle seam; callers retain admission, storage and run control.

No CLI, daemon, credential configuration, inventory-difference claim or retry loop.
capture(response, phase, requested_epoch) must use the caller's already protected
private SDK sink and return path/sha256/bytes/private_protection. Existing Can
capture_sdk_response is one such binding. Never pass its raw response to a log.
"""
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from scripts.colab_cli_20261020.allocation_intent import record, read
from scripts.colab_cli_20261020.m2_v4.owner_identity import identity

SCHEMA = 'doastra.runtime.attempt.v1'
NO_CAP = 'NO_USER_CAP'
LEASE = 'NOT_EXPOSED_BY_INSTALLED_SDK'


def process_observation(expected):
    """Read only; PID plus creation/start ticks and Linux boot, never PID alone."""
    if type(expected.get('pid')) is not int or not (
            'creation_epoch' in expected or {'startticks', 'boot_id'} <= expected.keys()):
        raise ValueError('Exact process creation identity required')
    try:
        actual = identity(expected['pid'])
    except (ValueError, FileNotFoundError, ProcessLookupError):
        return dict(status='ABSENT',observed_epoch=time.time())
    except OSError:
        return dict(status='OBSERVATION_UNAVAILABLE',observed_epoch=time.time())
    return dict(status='MATCH' if all(expected.get(k)==v for k,v in actual.items())
                else 'IDENTITY_MISMATCH',actual=actual,observed_epoch=time.time())


def _live(intent):
    if process_observation(intent['controller'])['status'] != 'MATCH':
        raise ValueError('Original exact controller not live; explicit handoff required')


def _scope(directory, owner_thread, run_id):
    intent = read(Path(directory)/'INTENT.json')
    if (intent['schema'] != SCHEMA or intent['owner_thread'] != owner_thread
            or intent['run_id'] != run_id):
        raise ValueError('Wrong immutable runtime scope')
    uuid.UUID(intent['notebook_uuid'])
    return intent


def _capture(directory, intent, response, phase, capture, started):
    proof = capture(response, phase, started)
    raw = Path(proof['private_path']).read_bytes()
    if (not proof['private_protection']['verified'] or len(raw) != proof['bytes']
            or hashlib.sha256(raw).hexdigest() != proof['sha256']
            or json.loads(raw) != response.model_dump(mode='json',by_alias=True)):
        raise ValueError('Full protected SDK capture/readback required before binding')
    receipt = dict(notebook_uuid=intent['notebook_uuid'],phase=phase,
                   private_path=proof['private_path'],sha256=proof['sha256'],
                   bytes=proof['bytes'],observed_epoch=time.time())
    record(Path(directory)/('CAPTURE_'+uuid.uuid4().hex+'.json'),receipt)
    return receipt


def _bind(directory, intent, response, provider, capture_receipt):
    endpoint = provider.existing_endpoint(response)
    if not endpoint:
        return dict(status='ALLOCATION_UNKNOWN_NO_REPLAY',notebook_uuid=intent['notebook_uuid'])
    path = Path(directory)/'BINDING.json'
    binding = {k:intent[k] for k in ('schema','owner_thread','run_id','notebook_uuid',
        'alias','contract_sha256','ticket_sha256','controller','requested_epoch','requested')}
    binding.update(endpoint=endpoint,provider_VM_lease=LEASE,capture=capture_receipt)
    if path.exists():
        old = read(path)
        if any(old[k] != binding[k] for k in binding if k != 'capture'):
            raise ValueError('Same UUID returned a different immutable binding')
        binding = old
    else:
        record(path,binding)  # Ownership proof survives alias storage failure.
    _live(intent)
    provider.bind(intent,response)  # Must refuse an existing foreign alias.
    record(Path(directory)/('ALIAS_'+uuid.uuid4().hex+'.json'),dict(
        endpoint=endpoint,notebook_uuid=intent['notebook_uuid'],observed_epoch=time.time()))
    return dict(status='EXACT_RESPONSE_BOUND',endpoint=endpoint,notebook_uuid=intent['notebook_uuid'])


def allocate_once(directory, scope, provider, capture, admit):
    """One assign only, behind caller's fresh admission. Never call for old runs."""
    for key in ('owner_thread','run_id','alias','contract_sha256','ticket_sha256'):
        if not isinstance(scope.get(key),str) or not scope[key]:
            raise ValueError('Explicit immutable scope required: '+key)
    if scope.get('user_time_cap') != NO_CAP or scope.get('user_CU_cap') != NO_CAP:
        raise ValueError('This prospective seam requires explicit NO_USER_CAP')
    provider.validate_request(scope['requested'])
    provider.check_alias_available(scope['alias'])
    admit(scope)  # Source/input/ticket/account admission belongs to original owner.
    # Direct controllers may default to self; short-lived SDK children must pass
    # the persistent controller's same-OS creation identity explicitly.
    controller = scope.get('controller') or identity(os.getpid())
    if process_observation(controller)['status'] != 'MATCH':
        raise ValueError('Exact persistent controller must be live before creating intent')
    intent = dict(scope,schema=SCHEMA,notebook_uuid=str(uuid.uuid4()),
                  controller=controller,requested_epoch=time.time(),provider_VM_lease=LEASE)
    directory = Path(directory)
    record(directory/'INTENT.json',intent)  # Exclusive + flush/fsync precedes SDK.
    phase = 'BEFORE_ASSIGN'
    try:
        _live(intent)
        phase = 'ASSIGN_ENTERED_OUTCOME_MAY_BE_UNKNOWN'
        record(directory/'ASSIGN_ENTERED.json',dict(notebook_uuid=intent['notebook_uuid'],epoch=time.time()))
        response = provider.assign(intent)
        phase = 'SDK_RETURN_CAPTURE'
        proof = _capture(directory,intent,response,'ASSIGN_RETURN',capture,intent['requested_epoch'])
        phase = 'BIND_OR_ALIAS'
        return _bind(directory,intent,response,provider,proof)
    except BaseException as error:
        record(directory/('INTERRUPTED_'+uuid.uuid4().hex+'.json'),dict(
            status='REQUIRES_SAME_UUID_GET_NO_REPLAY',phase=phase,
            error_type=type(error).__name__,notebook_uuid=intent['notebook_uuid'],epoch=time.time()))
        raise


def reconcile(directory, owner_thread, run_id, provider, capture, bind=False):
    """One exact UUID GET, no assign/POST, even after missing/lost SDK return."""
    intent = _scope(directory,owner_thread,run_id)
    started = time.time()
    response = provider.get_existing(intent)
    proof = _capture(directory,intent,response,'EXACT_UUID_GET_RETURN',capture,started)
    endpoint = provider.existing_endpoint(response)
    old_path = Path(directory)/'BINDING.json'
    if old_path.exists() and endpoint and read(old_path)['endpoint'] != endpoint:
        raise ValueError('Exact UUID GET conflicts with previous endpoint; no control')
    if bind:
        _live(intent)
        return _bind(directory,intent,response,provider,proof)
    return dict(status='SAME_UUID_ENDPOINT_OBSERVED' if endpoint else 'ALLOCATION_UNKNOWN_NO_REPLAY',
                endpoint=endpoint,notebook_uuid=intent['notebook_uuid'],binding_performed=False)


def release_exact(directory, owner_thread, run_id, provider):
    """One account OAuth unassign, then exact inventory readback. No kernel proxy."""
    intent = _scope(directory,owner_thread,run_id)
    _live(intent)
    binding = read(Path(directory)/'BINDING.json')
    for key in ('owner_thread','run_id','notebook_uuid','controller','contract_sha256','ticket_sha256'):
        if binding[key] != intent[key]:
            raise ValueError('Release binding differs from original creation proof')
    proof = binding['capture']
    raw = Path(proof['private_path']).read_bytes()
    if (len(raw) != proof['bytes'] or hashlib.sha256(raw).hexdigest() != proof['sha256']
            or json.loads(raw).get('endpoint') != binding['endpoint']):
        raise ValueError('Release endpoint not supported by complete original SDK capture')
    attempt = Path(directory)/('release_'+uuid.uuid4().hex)
    request = dict(endpoint=binding['endpoint'],notebook_uuid=intent['notebook_uuid'],
                   requested_epoch=time.time(),transport='ACCOUNT_OAUTH_NO_KERNEL_PROXY')
    record(attempt/'REQUEST.json',request)
    errors = []
    try:
        provider.unassign(binding['endpoint'])
        request['request_returned'] = True
    except Exception as error:
        errors.append(dict(phase='unassign',error_type=type(error).__name__))
        request['request_returned'] = False
    try:
        endpoints = provider.endpoints()
        status = 'RELEASE_CONFIRMED' if binding['endpoint'] not in endpoints else 'RELEASE_UNKNOWN'
        request['absence_observed_epoch'] = time.time() if status=='RELEASE_CONFIRMED' else None
    except Exception as error:
        errors.append(dict(phase='inventory',error_type=type(error).__name__))
        status = 'RELEASE_UNKNOWN'
    result = dict(request,status=status,errors=errors,observed_epoch=time.time(),
                  cloud_self_release_verified=False)
    record(attempt/'RESULT.json',result)
    return result


class OfficialProvider:
    """Bind an already authenticated official SDK; never log/configure credentials."""
    def __init__(self,client,store):
        self.client,self.store = client,store

    @staticmethod
    def validate_request(request):
        from colab_cli.client import Variant,Accelerator,Shape
        if set(request) != {'variant','accelerator','shape'}:
            raise ValueError('Explicit SDK variant/accelerator/shape required')
        Variant(request['variant']);Accelerator(request['accelerator'])
        if request['shape'] is not None:Shape(request['shape'])

    @staticmethod
    def _kwargs(intent):
        from colab_cli.client import Variant,Accelerator,Shape
        r = intent['requested']
        return dict(variant=Variant(r['variant']),accelerator=Accelerator(r['accelerator']),
                    shape=None if r['shape'] is None else Shape(r['shape']))

    def assign(self,intent):
        return self.client.assign(uuid.UUID(intent['notebook_uuid']),**self._kwargs(intent))

    def check_alias_available(self,alias):
        if self.store.get(alias) is not None:
            raise ValueError('Existing alias requires exact UUID reconciliation, not allocation')

    def get_existing(self,intent):
        return self.client._get_assignment(uuid.UUID(intent['notebook_uuid']),**self._kwargs(intent))

    @staticmethod
    def existing_endpoint(response):
        from colab_cli.client import Assignment,PostAssignmentResponse
        return response.endpoint if isinstance(response,(Assignment,PostAssignmentResponse)) else None

    def bind(self,intent,response):
        from colab_cli.client import Shape
        from colab_cli.state import SessionState
        endpoint = self.existing_endpoint(response)
        matches = [x for x in self.client.list_assignments() if x.endpoint==endpoint]
        r = intent['requested']
        if (len(matches)!=1 or matches[0].accelerator.value!=r['accelerator']
                or matches[0].machine_shape != (Shape.STANDARD if r['shape'] is None else Shape(r['shape']))):
            raise ValueError('Actual response endpoint hardware differs')
        old = self.store.get(intent['alias'])
        if old is not None and old.endpoint != endpoint:
            raise ValueError('Alias belongs to another endpoint')
        proxy = response.runtime_proxy_info
        # Same endpoint may refresh expired proxy credentials after exact UUID GET.
        self.store.add(SessionState(name=intent['alias'],endpoint=endpoint,token=proxy.token,
            url=proxy.url,token_expires_at=proxy.expires_at(),variant=r['variant'],
            accelerator=r['accelerator'],machine_shape=matches[0].machine_shape.name))

    def unassign(self,endpoint):
        return self.client.unassign(endpoint)

    def endpoints(self):
        return [x.endpoint for x in self.client.list_assignments()]
