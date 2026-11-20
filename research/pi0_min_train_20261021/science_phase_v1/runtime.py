"""Consume an already-owned runtime binding; never assign or release a VM."""
from pathlib import Path
import time
import uuid
from research.pi0_min_train_20261021.core import read,sha


def bind(root,binding,contract):
    import sys
    if sys.platform!='linux':raise ValueError('Actual cloud worker is Linux-only')
    root=Path(root).resolve()
    if binding.get('status')!='R0_SCOPE_AND_PUBLIC_RUNTIME_BOUND':
        raise ValueError('Actual scoped runtime binding missing')
    if binding['owner_thread']!='01a15efa-5115-7262-9b5e-9f2796bd831e':raise ValueError('Wrong owner')
    uuid.UUID(binding['notebook_uuid'])
    if not binding['endpoint'] or binding['scientific_contract_sha256']!=sha(contract):raise ValueError('Wrong runtime/scientific identity')
    if binding['cross_vm_compute_resume']!='NOT_QUALIFIED':raise ValueError('Cross-VM capability must not be invented')
    if type(binding['closeout_reserve_seconds']) is not int or binding['closeout_reserve_seconds']<=0:
        raise ValueError('Explicit closeout credential reserve required')
    for name,digest in binding['source_and_asset_sha256'].items():
        path=(root/name).resolve();path.relative_to(root)
        if sha(path)!=digest:raise ValueError('Bound runtime source/asset differs: '+name)
    for name in ('PUBLIC_STORAGE.json','NAMESPACE.json'):
        if name not in binding['source_and_asset_sha256']:raise ValueError('Storage binding omitted')
    if read(root/'NAMESPACE.json')['line']!='pi0':raise ValueError('Wrong storage namespace')
    return Boundary(root,binding)


class Boundary:
    def __init__(self,root,binding):self.root,self.binding=Path(root),binding
    def credential_deadline(self):
        # Read current producer-updated access, not the initial token's TTL.
        return read(self.root/'.private/access.json')['expires_at_epoch']-self.binding['closeout_reserve_seconds']
    def reason(self):
        if (self.root/'STOP').exists():return 'SCOPED_STOP'
        if time.time()>=self.credential_deadline():
            return 'ACCESS_SAVE_BOUNDARY_NOT_VM_LEASE'
        return None
    def before_phase(self):
        reason=self.reason()
        if reason:raise RuntimeError(reason)
    def stop_requested(self):return self.reason() is not None

    def follow_credentials(self,ledger):
        # Native callbacks can be frequent. Refresh the local expiry observation
        # at most once per second; never turn its initial value into a VM lease.
        cache={'checked':0.,'deadline':ledger.deadline}
        def tick():
            now=time.time()
            if now-cache['checked']>=1:
                cache.update(checked=now,deadline=self.credential_deadline())
                ledger.deadline=cache['deadline']
            if now>=cache['deadline']:raise TimeoutError('ACCESS_SAVE_BOUNDARY_NOT_VM_LEASE')
        ledger.tick=tick
