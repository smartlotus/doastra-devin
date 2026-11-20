"""Small Contents ABI for the original MX host Exchange.

Requires an external, authenticated live private byte transport. This class is
not that transport, does not mint tokens and never asserts provider readiness.
"""
import json
from pathlib import Path, PurePosixPath


class PrivateContents:
    def __init__(self, remote_root, read_bytes, write_bytes):
        self.root = PurePosixPath(remote_root)
        if not self.root.is_absolute() or '..' in self.root.parts:
            raise ValueError('Exact absolute worker private root required')
        self.read_bytes, self.write_bytes = read_bytes, write_bytes

    def _path(self, remote):
        p = PurePosixPath(remote)
        if '..' in p.parts or '\\' in remote or p.as_posix() != remote:
            raise ValueError('Unsafe remote private path')
        p.relative_to(self.root)
        if p == self.root:
            raise ValueError('File required')
        return str(p)

    def _content(self, raw):
        if not isinstance(raw, bytes) or len(raw) > 65536:
            raise ValueError('Bounded JSON bytes required')
        value = json.loads(raw)
        def check(v):
            if isinstance(v, dict):
                if any(k in v for k in ('refresh_token', 'client_secret', 'private_key')):
                    raise ValueError('Master credentials forbidden')
                if 'access_token' in v and set(v) != {'access_token', 'expires_at_epoch', 'scopes'}:
                    raise ValueError('Exact access-only schema required')
                for child in v.values(): check(child)
            elif isinstance(v, list):
                for child in v: check(child)
        check(value)
        return raw

    def upload(self, local, remote):
        target = self._path(remote); raw = self._content(Path(local).read_bytes())
        self.write_bytes(target, raw)  # No retry of an ambiguous mutation.
        if self._content(self.read_bytes(target)) != raw:
            raise ValueError('Private transport full byte readback differs')

    def download(self, remote, local):
        raw = self._content(self.read_bytes(self._path(remote)))
        # Caller owns private-directory ACL and unique destination names.
        with Path(local).open('xb') as output:
            output.write(raw)
