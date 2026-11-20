"""Mirror a local T1 exchange base to the event-scoped Contents store.

The packet's boundary writes T1_REQUEST locally and waits for a local
T1_OFFER; on a remote VM that offer can only arrive through the provider.  This
watcher serves any data_renew_NNN / qualification_renewal event by pushing the
local request, pulling the candidate and offer, then pushing the activated slot
and ACTIVE receipt and pulling CONFIRM.  It never creates credentials.
"""
import json
import threading
import time
from pathlib import Path

from . import contents as contents_module


class Mailbox(threading.Thread):
    def __init__(self, backend, private, remote, context, base, deadline, *, poll=0.05):
        super().__init__(name='b1-t1-mailbox', daemon=True)
        self.backend = backend
        self.private_root = Path(private)
        self.remote = remote
        self.context = dict(context)
        self.base = Path(base)
        self.deadline = deadline
        self.poll = poll
        self.served = set()
        self.errors = {}
        self._stop = threading.Event()

    def contents_for(self, rid):
        private = self.private_root / rid
        private.mkdir(parents=True, exist_ok=True)
        return contents_module.Contents(self.backend, private, self.remote,
                                        self.context, rid), private

    def serve(self, rid):
        event, _ = self.contents_for(rid)
        try:
            event.upload(self.base / ('T1_REQUEST_' + rid + '.json'),
                         self.remote + '/T1_REQUEST_' + rid + '.json')
            offer_name = 'T1_OFFER_' + rid + '.json'
            while time.time() < self.deadline:
                try:
                    event.download(self.remote + '/' + offer_name, self.base / offer_name)
                    break
                except FileNotFoundError:
                    time.sleep(self.poll)
            else:
                raise TimeoutError('OFFER wait expired')
            offer = json.loads((self.base / offer_name).read_bytes())
            candidate = offer['candidate_path']
            event.download(self.remote + '/' + candidate, self.base / candidate)
            active_name = 'T1_ACTIVE_' + rid + '.json'
            while time.time() < self.deadline:
                if (self.base / active_name).exists() and (self.base / 'private/access.json').exists():
                    break
                time.sleep(self.poll)
            else:
                raise TimeoutError('ACTIVE wait expired')
            event.upload(self.base / 'private/access.json', self.remote + '/private/access.json')
            event.upload(self.base / active_name, self.remote + '/' + active_name)
            confirm_name = 'T1_CONFIRM_' + rid + '.json'
            while time.time() < self.deadline:
                try:
                    event.download(self.remote + '/' + confirm_name, self.base / confirm_name)
                    return
                except FileNotFoundError:
                    time.sleep(self.poll)
            raise TimeoutError('CONFIRM wait expired')
        except BaseException as error:
            self.errors[rid] = type(error).__name__ + ': ' + str(error)[:200]

    def run(self):
        while not self._stop.is_set() and time.time() < self.deadline:
            for path in sorted(self.base.glob('T1_REQUEST_*.json')):
                rid = path.stem[len('T1_REQUEST_'):]
                if rid in self.served:
                    continue
                self.served.add(rid)
                threading.Thread(target=self.serve, args=(rid,), daemon=True).start()
            time.sleep(self.poll)

    def stop(self):
        self._stop.set()
