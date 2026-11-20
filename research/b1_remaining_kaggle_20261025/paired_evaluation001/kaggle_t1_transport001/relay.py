"""Bounded worker/host relay for the original B1 T1 handshake.

The relay only mirrors the immutable event files through ``Contents``.  The
original protocol remains the authority for activation, rollback and STOP;
this module supplies the Kaggle transport wiring and never creates a VM or a
credential.  A caller provides the existing authenticated owner and chooses
the finite deadline for this event.
"""
import json
import os
import time
from pathlib import Path


class RelayTimeout(RuntimeError):
    pass


class Mirror:
    """Map one worker directory to one event-scoped remote Contents root."""

    def __init__(self, contents, local_root):
        self.contents = contents
        self.local_root = Path(local_root)

    def _local(self, name):
        if not isinstance(name, str) or name.startswith('/') or '\\' in name:
            raise ValueError('Relative POSIX event path required')
        path = Path(*name.split('/'))
        if '..' in path.parts:
            raise ValueError('Event path traversal')
        out = self.local_root / path
        if out.is_symlink() or self.local_root.is_symlink():
            raise ValueError('Linked relay root')
        return out

    def push(self, name):
        path = self._local(name)
        self.contents.upload(path, self.contents.remote.as_posix() + '/' + name)

    def pull(self, name):
        path = self._local(name)
        self.contents.download(self.contents.remote.as_posix() + '/' + name, path)

    def pull_to(self, name, target):
        """Download one event object to an explicit staging path."""
        target = Path(target)
        if target.is_symlink() or target.parent.is_symlink():
            raise ValueError('Linked relay staging path')
        self.contents.download(self.contents.remote.as_posix() + '/' + name, target)

    def wait_pull(self, name, deadline):
        while time.time() < deadline:
            try:
                self.pull(name)
                return self._local(name)
            except FileNotFoundError:
                time.sleep(.02)
        raise RelayTimeout('Bounded event mirror wait expired: ' + name)


def _protocol_modules(directory):
    """Load the frozen protocol modules without modifying their source."""
    import importlib.util
    import sys
    directory = Path(directory)
    previous = {n: sys.modules.get(n) for n in ('protocol', 'boundary', 'controller_offer')}
    loaded = {}
    for name in ('protocol', 'boundary', 'controller_offer'):
        spec = importlib.util.spec_from_file_location(name, directory / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        loaded[name] = module
    return loaded, previous


def worker_exchange(base, state, objects, binding, campaign, contents,
                    protocol_dir, request_id, deadline, modules=None):
    """Run one worker boundary while the host side mirrors its event files.

    ``host_exchange`` must run concurrently and is the sole publisher of the
    OFFER/CONFIRM records.  The worker side publishes its request, imports the
    candidate and active receipt, then publishes the active slot for host
    confirmation.  Any timeout is terminal for this request and is not
    automatically replayed.
    """
    modules, previous = (modules, {}) if modules is not None else _protocol_modules(protocol_dir)
    protocol, boundary = modules['protocol'], modules['boundary']
    base = Path(base)
    mirror = Mirror(contents, base)
    try:
        result = {'value': None, 'error': None}
        def run():
            try:
                result['value'] = boundary.ensure(base, state, objects, binding,
                                                  campaign, request_id=request_id)
            except BaseException as error:
                result['error'] = error
        import threading
        thread = threading.Thread(target=run, name='b1-t1-worker', daemon=True)
        thread.start()
        request_name = 'T1_REQUEST_' + request_id + '.json'
        # The request is local and immutable; publish it once it appears.
        while time.time() < deadline:
            if (base / request_name).exists():
                mirror.push(request_name)
                break
            time.sleep(.02)
        else:
            raise RelayTimeout('Worker request was not created')
        offer_name = 'T1_OFFER_' + request_id + '.json'
        offer_path = base / offer_name
        staged = base / ('.' + offer_name + '.stage')
        # The candidate name is bound by the offer.  Stage the offer until the
        # candidate bytes exist, so the worker never observes an OFFER whose
        # candidate has not been mirrored yet (the frozen boundary validates
        # both immediately after the OFFER appears).
        while time.time() < deadline:
            try:
                mirror.pull_to(offer_name, staged)
                break
            except FileNotFoundError:
                time.sleep(.02)
        else:
            raise RelayTimeout('Bounded event mirror wait expired: ' + offer_name)
        offer = json.loads(staged.read_bytes())
        candidate_name = offer['candidate_path']
        mirror.pull(candidate_name)
        os.replace(staged, offer_path)
        active_name = 'T1_ACTIVE_' + request_id + '.json'
        # boundary.ensure creates ACTIVE after candidate validation.
        while time.time() < deadline and not (base / active_name).exists():
            time.sleep(.02)
        if not (base / active_name).exists():
            raise RelayTimeout('Worker active receipt was not created')
        mirror.push('private/access.json')
        mirror.push(active_name)
        confirm_name = 'T1_CONFIRM_' + request_id + '.json'
        mirror.wait_pull(confirm_name, deadline)
        thread.join(max(0, deadline - time.time()))
        if thread.is_alive():
            raise RelayTimeout('Worker boundary did not close before deadline')
        if result['error']:
            raise result['error']
        return result['value']
    finally:
        for name, old in previous.items():
            if old is None:
                import sys
                sys.modules.pop(name, None)
            else:
                import sys
                sys.modules[name] = old


def host_exchange(contents, host_root, binding, auth, protocol_dir,
                  private, request_id, deadline, modules=None):
    """Consume one remote request and complete the original host handshake."""
    modules, previous = (modules, {}) if modules is not None else _protocol_modules(protocol_dir)
    protocol, offer = modules['protocol'], modules['controller_offer']
    host_root = Path(host_root)
    mirror = Mirror(contents, host_root)
    try:
        remote = contents.remote.as_posix()
        if not isinstance(request_id, str):
            raise ValueError('Explicit event request ID required')
        request_name = 'T1_REQUEST_' + request_id + '.json'
        mirror.wait_pull(request_name, deadline)
        request = json.loads((host_root / request_name).read_bytes())
        rid = request['request_id']
        if not rid.startswith(('data_renew_', 'qualification_renewal')):
            raise ValueError('Unexpected B1 request event')
        # The request was already mirrored by the worker; controller_offer
        # publishes candidate and OFFER using the same immutable Contents.
        result = offer.from_existing_auth(auth, request, contents, remote,
                                          private, binding)
        active_name = 'T1_ACTIVE_' + rid + '.json'
        mirror.wait_pull(active_name, deadline)
        offer.confirm(host_root / active_name, request, contents, remote,
                      private, binding)
        return result
    finally:
        import sys
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
