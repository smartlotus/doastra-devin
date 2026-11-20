"""Prospective allocation persistence; never retry POST or guess an endpoint.

Integrated into the prospective m2_v4 entry, not the frozen R3 launcher.
Callers must supply the current resource
grant and configure the existing official client before invoking this module.
"""
import json
import math
import os
from pathlib import Path
import time
import uuid


def record(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def validate_scope(scope, now):
    for field in ('contract_id', 'alias', 'owner_thread', 'ticket_sha256'):
        if not isinstance(scope.get(field), str) or not scope[field]:
            raise ValueError('Explicit scope identity required: ' + field)
    if (type(scope.get('maximum_assignments')) is not int
            or scope['maximum_assignments'] != 1 or scope.get('accelerator') != 'NONE'
            or scope.get('machine_shape') != 'STANDARD'):
        raise ValueError('One standard CPU only')
    for field in ('latest_request_epoch', 'absolute_hard_deadline', 'maximum_lease_seconds'):
        value = scope.get(field)
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError('Finite positive bound required: ' + field)
    if now >= min(scope['latest_request_epoch'], scope['absolute_hard_deadline']):
        raise ValueError('New allocation window expired')


def allocate_once(directory, scope, provider):
    """One paid request; its UUID and original lease start precede the API call."""
    directory = Path(directory)
    started = time.time()
    validate_scope(scope, started)
    intent = dict(scope, notebook_uuid=str(uuid.uuid4()), requested_wall=started,
                  hard_deadline=min(started + scope['maximum_lease_seconds'],
                                    scope['absolute_hard_deadline']))
    # Exclusive creation refuses a duplicate before any provider request.
    record(directory / 'INTENT.json', intent)
    phase = 'BEFORE_PROVIDER_CALL'
    try:
        validate_scope(scope, time.time())
        phase = 'ASSIGNMENT_API_ENTERED'
        response = provider.assign(intent['notebook_uuid'])
        record(directory / 'private/ASSIGNMENT_RETURN.json', provider.private_value(response))
        endpoint = provider.existing_endpoint(response)
        if endpoint is None:
            raise ValueError('Allocation returned no existing endpoint')
        record(directory / 'ASSIGNMENT_RETURN_RECEIPT.json', dict(
            notebook_uuid=intent['notebook_uuid'], endpoint=endpoint,
            observed_wall=time.time(), contract_id=intent['contract_id']))
        # A failure here still leaves the original response and exact endpoint.
        provider.bind(intent, response)
        record(directory / 'BOUND.json', dict(endpoint=endpoint, **intent))
        return endpoint
    except BaseException as exc:
        record(directory / 'INTERRUPTED.json', dict(
            status='REQUESTED_ALLOCATION_OUTCOME_REQUIRES_RECONCILIATION',
            notebook_uuid=intent['notebook_uuid'], error_type=type(exc).__name__,
            phase=phase, observed_wall=time.time(), automatic_POST_retry=False))
        raise


def reconcile_same_request(directory, provider):
    """Read only: use the recorded UUID with GET, never assign/POST or bind."""
    directory = Path(directory)
    intent = read(directory / 'INTENT.json')
    response = provider.get_existing(intent['notebook_uuid'])
    capture = directory / ('GET_' + uuid.uuid4().hex)
    record(capture / 'private/RESPONSE.json', provider.private_value(response))
    endpoint = provider.existing_endpoint(response)
    result = dict(notebook_uuid=intent['notebook_uuid'], endpoint=endpoint,
                  observed_wall=time.time(), contract_id=intent['contract_id'],
                  original_requested_wall=intent['requested_wall'],
                  original_hard_deadline=intent['hard_deadline'],
                  status='EXISTING_SAME_UUID_ENDPOINT' if endpoint else
                         'NO_EXISTING_ENDPOINT_IN_THIS_GET_RESPONSE',
                  allocation_POST_calls=0, binding_performed=False)
    record(capture / 'RECEIPT.json', result)
    return result


class OfficialCPUProvider:
    """Uses the installed official SDK and the caller's existing local store."""
    def __init__(self, client, store):
        self.client, self.store = client, store

    def assign(self, notebook_uuid):
        from colab_cli.client import Accelerator, Variant
        return self.client.assign(uuid.UUID(notebook_uuid), variant=Variant.DEFAULT,
                                  accelerator=Accelerator.NONE, shape=None)

    def get_existing(self, notebook_uuid):
        from colab_cli.client import Accelerator, Variant
        # Installed SDK source verified: this issues GET only. In contrast,
        # client.assign can follow its GET with a paid POST and is forbidden here.
        return self.client._get_assignment(uuid.UUID(notebook_uuid),
            variant=Variant.DEFAULT, accelerator=Accelerator.NONE, shape=None)

    @staticmethod
    def private_value(response):
        return response.model_dump(mode='json', by_alias=True)

    @staticmethod
    def existing_endpoint(response):
        from colab_cli.client import Assignment, PostAssignmentResponse
        if isinstance(response, (Assignment, PostAssignmentResponse)):
            return response.endpoint
        return None  # GET proposal is not a VM; never turn it into a POST.

    def bind(self, intent, response):
        from colab_cli.client import Accelerator, Shape, Variant
        from colab_cli.state import SessionState
        endpoint = self.existing_endpoint(response)
        matches = [a for a in self.client.list_assignments() if a.endpoint == endpoint]
        if (len(matches) != 1 or matches[0].accelerator != Accelerator.NONE
                or matches[0].machine_shape != Shape.STANDARD):
            raise ValueError('Actual same-response endpoint is not a standard CPU')
        if time.time() >= intent['hard_deadline']:
            raise ValueError('Original lease expired; binding cannot restart its clock')
        existing = self.store.get(intent['alias'])
        if existing is not None:
            raise ValueError('Existing alias requires explicit reconciliation')
        info = response.runtime_proxy_info
        self.store.add(SessionState(name=intent['alias'], endpoint=endpoint,
            token=info.token, url=info.url, token_expires_at=info.expires_at(),
            variant=Variant.DEFAULT.value, accelerator=Accelerator.NONE.value,
            machine_shape=Shape.STANDARD.name))
