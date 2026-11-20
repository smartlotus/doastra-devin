"""Transport hooks around original MX BoundaryAccess/Exchange; no new service."""
from contextlib import contextmanager
import json
from pathlib import Path
import re
import time
from research.act_time_mix_20261021.formal_v1.access_worker import BoundaryAccess
from research.act_time_mix_20261021.formal_v1.access_exchange import credential
from research.pusht_act_pool_20261021.portable_unit.manifest import read, sha


def request_id(rid):
    if not isinstance(rid, str) or not re.fullmatch('[A-Za-z0-9_-]{1,64}', rid):
        raise ValueError('Exact original MX event ID required')
    return rid


class MailboxBoundaryAccess(BoundaryAccess):
    def __init__(self, cfg, run, auth, store, *, mailbox, **kwargs):
        if mailbox.store is not store or store.api.auth is not auth:
            raise ValueError('Same original Store and ShortAuth required')
        super().__init__(cfg, run, auth, store, **kwargs)
        self.mailbox = mailbox
        self.remote_private = mailbox.base + '/private'
        self.remote_exchange = mailbox.base + '/exchange'

    def _wait(self, path, request, end):
        path = Path(path); rid = request_id(request['request_id'])
        remote = self.remote_exchange + '/' + rid
        # Preserve original protocol files and original promotion/provider probe.
        if path.name == 'OFFER.json':
            credential(self.active.read_bytes(), sha(self.active), self.active.stat().st_size,
                       120, self.now())
            self.mailbox.upload(path.parent/'REQUEST.json', remote+'/REQUEST.json')
            print(json.dumps({'mx_boundary_request_id': rid}), flush=True)
        elif path.name == 'CONFIRM.json':
            self.mailbox.upload(self.active, self.remote_private+'/active_'+rid+'.json')
            self.mailbox.upload(path.parent/'ACTIVE.json', remote+'/ACTIVE.json')
        elif path.name == 'ACCEPTED.json':
            self.mailbox.upload(path.parent/'TERMINAL.json', remote+'/TERMINAL.json')
        else: raise ValueError('Unexpected original MX wait')
        pause = 2
        while not path.exists():
            if (self.run/'STOP').exists() and not request.get('save_only', False):
                raise RuntimeError('STOP during original closed boundary')
            if self.now() >= request['deadline_epoch'] or time.monotonic() >= end:
                raise TimeoutError('Original MX exchange deadline exhausted')
            try: self.mailbox.download(remote+'/'+path.name, path)
            except FileNotFoundError:
                self.sleep(min(pause, max(.01, request['deadline_epoch']-self.now())))
                pause = min(8, pause*2)
        if path.name == 'OFFER.json':
            self.mailbox.download(self.remote_private+'/candidate_'+rid+'.json',
                                  self.private/('candidate_'+rid+'.json'))
        return super()._wait(path, request, end)


class HostContents:
    """Map the original mutable remote-active name to one immutable event slot."""
    def __init__(self, mailbox, remote_active_path):
        self.mailbox = mailbox; self.remote_active_path = remote_active_path; self.rid = None

    def upload(self, local, remote): return self.mailbox.upload(local, remote)

    def download(self, remote, local):
        if remote == self.remote_active_path:
            remote = self.mailbox.base+'/private/active_'+request_id(self.rid)+'.json'
        return self.mailbox.download(remote, local)

    def tick(self, original_exchange, rid):
        self.rid = request_id(rid)
        if original_exchange.contents is not self:
            raise ValueError('Original Exchange must own this Contents binding')
        return original_exchange.tick(dict(stage='NEED_ACCESS', request_id=self.rid))


@contextmanager
def installed_worker(mailbox):
    """Explicit runtime binding in one owned job process, leaving source unchanged.

    Root must freeze/admit this overlay before calling original scientific_entry.
    This context itself neither imports a model nor starts scientific work.
    """
    from research.act_time_mix_20261021.formal_v1 import access_worker
    if access_worker.BoundaryAccess is not BoundaryAccess:
        raise ValueError('Original MX binding already replaced')
    def factory(cfg, run, auth, store):
        # job.execute constructs the original Store; bind to that exact object.
        actual_mailbox = mailbox(store)
        return MailboxBoundaryAccess(cfg, run, auth, store, mailbox=actual_mailbox)
    access_worker.BoundaryAccess = factory
    try: yield
    finally: access_worker.BoundaryAccess = BoundaryAccess
