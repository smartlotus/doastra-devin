"""Prospective preexisting-endpoint rejection, composing frozen lifecycle v1.

The SDK's exact UUID response remains positive evidence. An immutable inventory
snapshot is a negative exclusion only, never an inventory-difference claim.
"""
import hashlib
from pathlib import Path
import time

from scripts.colab_maintenance_20261021.runtime import lifecycle as core

OfficialProvider=core.OfficialProvider
process_observation=core.process_observation
REVISION='REJECT_PREEXISTING_ENDPOINT_V2'
SNAPSHOT='BEFORE_ENDPOINTS.json'
IDENTITY=('owner_thread','run_id','alias','contract_sha256','ticket_sha256')


class PreexistingEndpointError(ValueError):
    pass


def _held(assert_held):
    # The caller keeps the same original shared transaction contract as v1.
    # A live gate check may be supplied without breaking existing call sites.
    if assert_held is not None:
        if not callable(assert_held):raise ValueError('Held transaction check must be callable')
        assert_held()


def _endpoints(values):
    if not isinstance(values,list) or any(not isinstance(x,str) or not x for x in values):
        raise ValueError('Successful explicit endpoint-list observation required')
    if len(values)!=len(set(values)):raise ValueError('Ambiguous duplicate inventory endpoint')
    return sorted(values)


def _scope(scope):
    for key in IDENTITY:
        if not isinstance(scope.get(key),str) or not scope[key]:raise ValueError('Explicit scope required: '+key)
    return {key:scope[key] for key in IDENTITY}


def _revision(directory,owner_thread,run_id):
    directory=Path(directory);intent=core._scope(directory,owner_thread,run_id)
    if intent.get('ownership_revision')!=REVISION:raise ValueError('Explicit prospective V2 ownership revision required')
    raw=(directory/SNAPSHOT).read_bytes();snapshot=core.read(directory/SNAPSHOT)
    if hashlib.sha256(raw).hexdigest()!=intent.get('before_inventory_sha256'):
        raise ValueError('Immutable before-inventory bytes differ')
    if snapshot.get('ownership_revision')!=REVISION or any(snapshot.get(k)!=intent.get(k) for k in IDENTITY):
        raise ValueError('Before-inventory scope differs')
    before=_endpoints(snapshot.get('before_endpoints'))
    if before!=intent.get('before_endpoints'):raise ValueError('Intent and original exclusion list differ')
    return intent,before


class _FreshOnlyProvider:
    def __init__(self,provider,before,assert_held=None):
        self.provider,self.before,self.assert_held=provider,frozenset(before),assert_held

    def __getattr__(self,name):return getattr(self.provider,name)

    def _reject(self,endpoint):
        if endpoint in self.before:raise PreexistingEndpointError('Endpoint existed before this request; no bind/alias/control')
        return endpoint

    def existing_endpoint(self,response):
        # Frozen core._bind calls this BEFORE creating BINDING or touching alias.
        return self._reject(self.provider.existing_endpoint(response))

    def assign(self,intent):
        _held(self.assert_held)
        return self.provider.assign(intent)

    def bind(self,intent,response):
        self.existing_endpoint(response)
        _held(self.assert_held)
        return self.provider.bind(intent,response)

    def unassign(self,endpoint):
        self._reject(endpoint)
        return self.provider.unassign(endpoint)


def allocate_once(directory,scope,provider,capture,admit,*,assert_held=None):
    directory=Path(directory);named=_scope(scope)
    if any((directory/name).exists() for name in ('INTENT.json','BINDING.json',SNAPSHOT,'BEFORE_INVENTORY_FAILED.json')):
        raise FileExistsError('Existing attempt retained; do not repeat assignment or replace its snapshot')
    _held(assert_held)
    try:
        before=_endpoints(provider.endpoints())
        _held(assert_held)
    except Exception as error:
        core.record(directory/'BEFORE_INVENTORY_FAILED.json',dict(named,ownership_revision=REVISION,
            status='PREALLOCATION_INVENTORY_UNAVAILABLE_NO_ASSIGN',error_type=type(error).__name__,epoch=time.time()))
        raise
    snapshot=dict(named,ownership_revision=REVISION,before_endpoints=before,observed_epoch=time.time(),
                  use='NEGATIVE_EXCLUSION_ONLY_NOT_OWNERSHIP_PROOF')
    core.record(directory/SNAPSHOT,snapshot)
    raw=(directory/SNAPSHOT).read_bytes()
    prospective=dict(scope,ownership_revision=REVISION,before_endpoints=before,
                     before_inventory_sha256=hashlib.sha256(raw).hexdigest())
    return core.allocate_once(directory,prospective,_FreshOnlyProvider(provider,before,assert_held),capture,admit)


def reconcile(directory,owner_thread,run_id,provider,capture,bind=False,*,assert_held=None):
    _,before=_revision(directory,owner_thread,run_id)
    if bind:_held(assert_held)
    return core.reconcile(directory,owner_thread,run_id,_FreshOnlyProvider(provider,before,assert_held),capture,bind)


def release_exact(directory,owner_thread,run_id,provider):
    _,before=_revision(directory,owner_thread,run_id)
    binding=core.read(Path(directory)/'BINDING.json')
    if binding.get('endpoint') in before:
        # Explicit before core release writes a release request or calls unassign.
        raise PreexistingEndpointError('Release refused: endpoint was in immutable before inventory')
    return core.release_exact(directory,owner_thread,run_id,_FreshOnlyProvider(provider,before))
