"""Explicit scoped renewal hooks around the reviewed phase caller."""
from pathlib import Path
import time
from research.pi0_min_train_20261021.core import read
from research.pi0_min_train_20261021.science_phase_v1.runtime import bind
from .renewal import worker_event


class RenewBoundary:
    def __init__(self,original,binding,storage_holder):
        self.original,self.binding,self.storage_holder=original,binding,storage_holder
    def ensure(self,kind):
        if (self.original.root/'STOP').exists():return False
        value=read(self.original.root/'.private/access.json')
        if value['expires_at_epoch']>time.time()+self.binding['renew_before_seconds']:return True
        storage=self.storage_holder.get('storage')
        if storage is None:return False
        request_binding=dict(endpoint=self.binding['endpoint'],notebook_uuid=self.binding['notebook_uuid'],
                             science_contract_sha256=self.binding['scientific_contract_sha256'])
        return worker_event(self.original.root,request_binding,storage,kind,
                            minimum=self.binding['renew_minimum_validity_seconds'])
    def before_phase(self):
        if not self.ensure('phase'):raise RuntimeError('Safe-boundary credential renewal did not complete')
        self.original.before_phase()
    def stop_requested(self):
        if not self.ensure('optimizer'):return True
        return self.original.stop_requested()
    def follow_credentials(self,ledger):self.original.follow_credentials(ledger)


def run(root,runtime_binding,contract,bootstrap_storage):
    """Bootstrap supplies its existing same-slot Store, never a new auth grant."""
    from .phase import execute
    holder={'storage':bootstrap_storage}
    def factory(root,binding,contract):
        if not (binding['closeout_reserve_seconds']<binding['renew_before_seconds']
                <binding['renew_minimum_validity_seconds']<=3500):
            raise ValueError('Renewal/closeout actual validity windows inconsistent')
        return RenewBoundary(bind(root,binding,contract),binding,holder)
    return execute(root,runtime_binding,contract,boundary_factory=factory,
                   on_storage=lambda storage:holder.update(storage=storage))
