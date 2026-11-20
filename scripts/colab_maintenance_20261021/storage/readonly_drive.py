"""Windows read-only facade over a frozen existing DriveAPI and ShortAuth.

Caller supplies its existing bounded, routed Requests session. No LocalAuth,
Store, fcntl, login, refresh, new namespace, upload or VM operation is used.
"""
import hashlib
import importlib.util
import os
from pathlib import Path
import re
from urllib.parse import urlsplit


def create(transport_path, transport_sha256, access_path, *, session):
    if os.name != 'nt': raise ValueError('This binding is for native Windows')
    path = Path(transport_path).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != transport_sha256:
        raise ValueError('Frozen original transport source differs')
    if session is None: raise ValueError('Explicit existing bounded route session required')
    spec = importlib.util.spec_from_file_location('s_frozen_readonly_drive', path)
    tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
    short = tr.ShortAuth(access_path)
    short.bearer()  # Real exact-schema/expiry check only, no refresh.
    api = tr.DriveAPI(short, session=session)
    class ReadOnly:
        def metadata(self, file_id):
            return api.metadata(file_id)
        def verify_bytes(self, file_id, expected_sha, max_bytes, output=None):
            return api.verify_bytes(file_id,expected_sha,max_bytes,output)
        def request(self, method, url, **kwargs):
            u = urlsplit(url)
            suffix = u.path.removeprefix('/drive/v3/files')
            file_read = suffix=='' or bool(re.fullmatch(r'/[A-Za-z0-9_-]{1,160}',suffix))
            if (method.upper()!='GET' or u.scheme!='https' or u.netloc!='www.googleapis.com'
                    or not u.path.startswith('/drive/v3/files') or not file_read
                    or suffix=='/generateIds' or u.query or u.fragment):
                raise ValueError('Only existing file/list GET reads allowed')
            return api.request('GET',url,**kwargs)
    return ReadOnly()
