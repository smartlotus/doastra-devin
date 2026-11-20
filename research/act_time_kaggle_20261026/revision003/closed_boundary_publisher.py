"""Renew only before science; never claim closed boundary after episode OPEN.

This revision replaces revision002 Publisher for live integration. The original
evaluator invokes `boundary` before ledger.open; put() only spends that grant.
"""
from pathlib import Path
import time
from research.act_time_20261021.formal_access import credential
from research.act_time_20261021.formal_contract import file_sha
from research.act_time_kaggle_20261026.provider_resume import Publisher, TIER
from research.act_time_kaggle_20261026.revision003.boundary_mailbox import require_bound_store


class ClosedBoundaryPublisher(Publisher):
    def __init__(self, store, prefix, worker):
        if store is not worker.mailbox.store or store.api.auth is not worker.auth:
            raise ValueError('Publisher must use exact worker mailbox Store and auth')
        super().__init__(store, prefix, worker.boundary)
        self.worker = worker

    def put(self, path, label):
        require_bound_store(self.store, self.worker.identity['namespace_parent_id'])
        # No REQUEST, refresh, or 'unit_open=false' assertion here. A provider
        # fault after OPEN preserves UNKNOWN, exactly as in the original ledger.
        credential(self.worker.auth.path, file_sha(self.worker.auth.path), time.time()+90)
        path = Path(path); expected, size = file_sha(path), path.stat().st_size
        receipt = self.store.put(path, 'act_time', self.prefix+'-'+label, expected, size)
        if (receipt.get('parent_id') != self.worker.identity['namespace_parent_id']
                or receipt.get('tier') != TIER or not receipt.get('file_id')
                or receipt.get('sha256') != expected or receipt.get('bytes') != size):
            raise ValueError('Real original Store receipt required')
        if self.store.api.verify_bytes(receipt['file_id'], expected, size) != size:
            raise ValueError('Provider readback length differs')
        if file_sha(path) != expected or path.stat().st_size != size:
            raise ValueError('Evidence changed during provider transfer')
        return receipt
